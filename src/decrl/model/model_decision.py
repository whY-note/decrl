from pathlib import Path

import torch
from torch import nn

from minimind.model.model_minimind import MiniMindConfig, MiniMindModel


ENCODERS = ("last", "attention", "cross", "joint")


class LoRALinear(nn.Module):
    """Train only the low-rank update. A zero B preserves the initial projection."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.b(self.a(self.dropout(x))) * self.scale


class AttentionPooling(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, tokens, mask):
        scores = self.score(tokens).squeeze(-1)
        if mask is not None:
            if not mask.bool().any(dim=1).all():
                raise ValueError("Attention mask has zero length for some sequences.")
            scores = scores.masked_fill(~mask.bool(), -torch.inf)
        return torch.bmm(scores.softmax(-1).unsqueeze(1), tokens).squeeze(1)


def _lengths(ids, mask):
    if mask is None:
        return ids.new_full((ids.size(0),), ids.size(1))
    lengths = mask.long().sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Attention mask has zero length for some sequences.")
    return lengths


class DecisionModel(nn.Module):
    """A frozen MiniMind with optional Q/V adapters and three decision heads."""

    def __init__(self, config: MiniMindConfig = None, *, encoder="last"):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"Unknown encoder: {encoder}")
        self.encoder = encoder
        self.lora = None
        self.config = config or MiniMindConfig()
        self.backbone = MiniMindModel(self.config).requires_grad_(False).eval()
        width = self.config.hidden_size
        self.fusion = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU())
        self.noul_head = nn.Linear(width, 1)
        self.choice_head = self._make_option_head()
        self.score_head = self._make_option_head()

        # Additional layers must not change the legacy DataLoader shuffle sequence.
        with torch.random.fork_rng(devices=[]):
            if encoder in ("attention", "cross"):
                self.state_pool = AttentionPooling(width)
            if encoder == "cross":
                self.query_proj = nn.Linear(2 * width, width)
                self.cross_attention = nn.MultiheadAttention(
                    width, self.config.num_attention_heads, batch_first=True
                )
                self.cross_norm = nn.LayerNorm(width)

    def _make_option_head(self):
        width = self.config.hidden_size
        return nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))

    def enable_lora(self, rank=8, alpha=16.0, dropout=0.05):
        if self.lora is not None or rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid or duplicate LoRA configuration.")
        self.lora = dict(rank=rank, alpha=alpha, dropout=dropout)
        for layer in self.backbone.layers:
            attn = layer.self_attn
            for name in ("q_proj", "v_proj"):
                base = getattr(attn, name)
                adapter = LoRALinear(base, **self.lora).to(base.weight)
                setattr(attn, name, adapter.train(self.training))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.lora:
            for layer in self.backbone.layers:
                layer.self_attn.q_proj.train(mode)
                layer.self_attn.v_proj.train(mode)
        return self

    def checkpoint(self, *, observation_format, max_length):
        return dict(
            state_dict=self.state_dict(),
            encoder=self.encoder,
            lora=self.lora,
            observation_format=observation_format,
            max_length=max_length,
        )

    @classmethod
    def from_checkpoint(cls, path: Path, config=None):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" not in saved:  # Legacy last-token weights
            saved = {"state_dict": saved}
        model = cls(config, encoder=saved.get("encoder", "last"))
        if saved.get("lora"):
            model.enable_lora(**saved["lora"])
        model.load_state_dict(saved.pop("state_dict"), strict=True)
        return model, saved

    def _encode(self, input_ids, attention_mask=None):
        tokens, _, _ = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        rows = torch.arange(len(tokens), device=tokens.device)
        return tokens[rows, _lengths(input_ids, attention_mask) - 1]

    def _joint(self, state_ids, state_mask, question_ids, question_mask, mapping, option_ids, valid, option_mask):
        """Encode [state, EOS, question, EOS, option] causally, sharing each state prefix.

        Right-align the real prefixes at the cache boundary. MiniMind uses
        relative rotary positions. Masking the leading pads avoids gaps before EOS.
        Each valid candidate has its own suffix. Noul gets a question-only suffix.
        """
        lengths = _lengths(state_ids, state_mask)
        positions = torch.arange(state_ids.size(1), device=state_ids.device)
        offsets = positions + lengths[:, None] - state_ids.size(1)
        prefix = state_ids.gather(1, offsets.clamp_min(0))
        prefix_mask = offsets >= 0

        # Noul rows have no valid options. Reserve one suffix for them.
        slots = valid.clone()
        slots[:, 0] |= ~valid.any(dim=1)
        q, col = slots.nonzero(as_tuple=True)
        states = mapping[q]
        qlen = _lengths(question_ids, question_mask)[q]
        eos = self.config.eos_token_id
        suffix = question_ids.new_full((len(q), 1 + question_ids.size(1)), eos)
        suffix[:, 1:] = question_ids[q]
        last = qlen
        if option_ids is not None:
            opts = option_ids[q, col]
            olen = (
                option_mask[q, col].sum(1) if option_mask is not None else opts.new_full((len(q),), opts.size(1))
            )
            suffix = nn.functional.pad(suffix, (0, opts.size(1) + 1), value=eos)
            suffix.scatter_(1, (qlen + 1)[:, None], eos)
            suffix.scatter_(1, (qlen + 2)[:, None] + torch.arange(opts.size(1), device=q.device), opts)
            last = torch.where(valid[q, col], qlen + 1 + olen, qlen)
        if prefix.size(1) + suffix.size(1) > self.config.max_position_embeddings:
            raise ValueError("Joint input exceeds the backbone position limit.")
        mask = torch.arange(suffix.size(1), device=q.device) <= last[:, None]
        state, cache, _ = self.backbone(prefix, attention_mask=prefix_mask, use_cache=True)
        past = [(k.index_select(0, states), v.index_select(0, states)) for k, v in cache]
        hidden, _, _ = self.backbone(
            suffix, past_key_values=past, attention_mask=torch.cat([prefix_mask[states], mask], dim=1)
        )
        rows = torch.arange(len(q), device=q.device)
        context = self.fusion(torch.cat([state[states, -1], hidden[rows, qlen]], dim=-1))
        pairs = torch.cat([context, hidden[rows, last]], dim=-1)
        packed = pairs.new_zeros((*slots.shape, pairs.size(-1)))
        packed[slots] = pairs
        # The first slot is the only slot consumed by the Noul head.
        return packed[:, 0, : context.size(-1)], packed

    def forward(
        self,
        state_ids,
        question_ids,
        option_ids=None,
        *,
        option_valid_mask=None,
        question_to_state,
        question_kinds,
        state_attention_mask=None,
        question_attention_mask=None,
        option_attention_mask=None,
    ):
        if len(question_ids) != len(question_to_state) or len(question_ids) != len(question_kinds):
            raise ValueError("Expected one state index and kind per question.")
        groups = {"noul": [], "choice": [], "score": []}
        for i, kind in enumerate(question_kinds):
            groups[kind].append(i)

        valid = option_valid_mask
        if (groups["choice"] or groups["score"]) and (valid is None or option_ids is None):
            raise ValueError("Option questions require candidate ids and a candidate mask.")
        if valid is None:
            valid = state_ids.new_zeros((len(question_ids), 1), dtype=torch.bool)
        if self.encoder == "joint":
            fused, pairs = self._joint(
                state_ids,
                state_attention_mask,
                question_ids,
                question_attention_mask,
                question_to_state,
                option_ids,
                valid,
                option_attention_mask,
            )
        else:
            if self.encoder == "last":
                state = self._encode(state_ids, state_attention_mask)
            else:
                tokens, _, _ = self.backbone(state_ids, attention_mask=state_attention_mask)
                state = self.state_pool(tokens, state_attention_mask)
            questions = self._encode(question_ids, question_attention_mask)
            fused = self.fusion(torch.cat([state[question_to_state], questions], dim=-1))
            if option_ids is not None:
                mask = option_attention_mask[valid] if option_attention_mask is not None else None
                vectors = self._encode(option_ids[valid], mask)
                options = vectors.new_zeros((*valid.shape, vectors.size(-1)))
                options[valid] = vectors
                if self.encoder == "cross":
                    query = self.query_proj(torch.cat([questions[:, None].expand_as(options), options], dim=-1))
                    memory = tokens[question_to_state]
                    pad = None if state_attention_mask is None else ~state_attention_mask[question_to_state].bool()
                    attended, _ = self.cross_attention(
                        query, memory, memory, key_padding_mask=pad, need_weights=False
                    )
                    context = self.cross_norm(query + attended)
                else:
                    context = fused[:, None].expand_as(options)
                pairs = torch.cat([context, options], dim=-1)

        outputs = {}
        indices = groups["noul"]
        if indices:
            outputs["noul"] = {"logits": self.noul_head(fused[indices]).squeeze(-1), "question_indices": indices}
        for kind, head in (("choice", self.choice_head), ("score", self.score_head)):
            indices = groups[kind]
            if indices:
                logits = head(pairs[indices]).squeeze(-1)
                outputs[kind] = dict(
                    logits=logits.masked_fill(~valid[indices], -torch.inf),
                    question_indices=indices,
                    mask=valid[indices],
                )
        return outputs
