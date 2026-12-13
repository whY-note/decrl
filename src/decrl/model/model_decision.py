import torch
from torch import nn
import torch.nn.functional as F

from minimind.model.model_minimind import MiniMindConfig, MiniMindModel


class DecisionModel(nn.Module):
    """Build the decision network."""

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()

        super().__init__()
        self.backbone = MiniMindModel(self.config)

        # fusion layer: fuse the state and question representations into a single context representation 
        self.fusion = nn.Sequential(
            nn.Linear(self.config.hidden_size * 2, self.config.hidden_size),
            nn.SiLU(),
        )

        # Noul head
        self.noul_head = nn.Linear(self.config.hidden_size, 1)
        
        # Choice head
        self.choice_head = self._make_option_head()

        # Score head
        self.score_head = self._make_option_head()

    def _make_option_head(self):
        return nn.Sequential(
            nn.Linear(self.config.hidden_size*2, self.config.hidden_size),
            nn.SiLU(),
            nn.Linear(self.config.hidden_size, 1),
        )

    @torch.no_grad()
    def _encode(self, 
                input_ids, 
                attention_mask = None
                ):
        self.backbone.eval() # TODO： 还需要吗？？
        
        hidden, past_key_values, aux_loss = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        
        if attention_mask is None:
            return hidden[:, -1, :]
        
        lengths = attention_mask.long().sum(dim=1)
        if (lengths == 0).any():
            raise ValueError("Attention mask has zero length for some sequences.")

        rows = torch.arange(hidden.size(0), device = hidden.device)
        return hidden[rows, lengths - 1, :]
  
    def forward(self,
                state_ids, # (Bs, Ls)
                question_ids, # (Bq, Lq)
                option_ids = None, # (Bo, K, Lo)
                *,
                option_valid_mask = None, # (Bo, K, Lo)
                question_to_state, # (Bq,) mapping from question index to state index
                question_kinds, # question kind, (Bq,)
                state_attention_mask = None,
                question_attention_mask = None,
                option_attention_mask = None,
                ):
        if question_ids.size(0) != len(question_to_state):
            raise ValueError("The number of questions must match the length of question_to_state.")
        
        # group by question kinds
        groups = {"noul": [], "choice": [], "score": []}
        for i, kind in enumerate(question_kinds):
            groups[kind].append(i)
        
        # Encode state, question, and option sequences
        state_hidden = self._encode(state_ids, state_attention_mask) # (Bs, h)
        question_hidden = self._encode(question_ids, question_attention_mask) # (Bq, h)
        question_states = state_hidden.index_select(0, question_to_state)      # [Bq, H]
        # Fuse state and question representations
        fused_hidden = self.fusion(torch.cat([question_states, question_hidden], dim=-1)) # (Bq, h)
        
        # Process each group of questions
        outputs = {}
        if groups['noul']:
            indices = groups['noul']
            noul_logits = self.noul_head(fused_hidden[indices]).squeeze(-1) # (B,)
            outputs['noul'] = {
                "logits": noul_logits,
                "question_indices": indices,
            }
        if groups['choice'] or groups['score']:
            # Encode options
            valid_option_attention_mask = option_attention_mask[option_valid_mask] if option_valid_mask is not None else None
            valid_option_ids = option_ids[option_valid_mask] if option_valid_mask is not None else option_ids
            valid_option_hidden = self._encode(valid_option_ids, valid_option_attention_mask) # (Bo, Lo)
            
            num_questions, num_options = option_valid_mask.shape
            option_hidden = valid_option_hidden.new_zeros(
                (num_questions, num_options, valid_option_hidden.size(-1))
            )
            option_hidden[option_valid_mask] = valid_option_hidden  # (Bq, K, h)

            fused_hidden_expand = fused_hidden.unsqueeze(1).expand(-1, num_options, -1) # expand state and question representation to match the number of options, i.e., (B, h) -> (B, K, h)
            pairwise_hidden = torch.cat([fused_hidden_expand, option_hidden], dim=-1) # concatenate the fused state and question representation with each option representation, i.e., (B, K, h) + (B, K, h) -> (B, K, 2h)

            if groups['choice']:
                indices = groups['choice']
                choice_logits = self.choice_head(pairwise_hidden[indices]).squeeze(-1) # (Bq, K)
                outputs['choice'] = {
                    "logits": choice_logits.masked_fill(~option_valid_mask[indices], float('-inf')),
                    "question_indices": indices,
                    "mask": option_valid_mask[indices], # only valid options for choice questions
                }
            if groups['score']:
                indices = groups['score']
                scores = self.score_head(pairwise_hidden[indices]).squeeze(-1) # (B, K)
                outputs['score'] = {
                    "logits": scores.masked_fill(~option_valid_mask[indices], float('-inf')),
                    "question_indices": indices,
                    "mask": option_valid_mask[indices], # only valid options for score questions
                }
                
        return outputs