import torch

from decrl.model.decision_schema import DecisionRequest


def prepare_decision_batch(requests: list[DecisionRequest], tokenizer, *, max_length: int | None = None):
    """Tokenize requests and keep question and option identifiers for the caller.

    Options are padded to [num_questions, max_options, option_seq_len].
    The boolean option_valid_mask marks real candidates in [num_questions, max_options].
    The three option fields are omitted when the batch contains only Noul questions.
    """
    question_texts = []
    option_texts = []
    question_to_state = []
    question_kinds = []
    option_counts = []
    metadata = []
    for request_index, request in enumerate(requests):
        for name, question in request.questions.items():
            option_ids = [option.id for option in question.options]
            if question.kind == "noul":
                if option_ids:
                    raise ValueError(f"Noul question {name!r} cannot have options.")
            elif question.kind in ("choice", "score"):
                if not option_ids:
                    raise ValueError(f"{question.kind} question {name!r} needs at least one option.")
            else:
                raise ValueError(f"Unknown question kind: {question.kind!r}.")

            if len(set(option_ids)) != len(option_ids):
                raise ValueError(f"Duplicate option IDs in question {name!r}.")

            question_texts.append(question.text)
            option_texts.extend(option.text for option in question.options)
            question_to_state.append(request_index)
            question_kinds.append(question.kind)
            option_counts.append(len(question.options))
            question_info = {"key": (request_index, name), "option_ids": option_ids}
            if question.kind == "score":
                values = [option.value for option in question.options]
                if any(value is None for value in values):
                    raise ValueError(f"Score options in question {name!r} need numeric values.")
                question_info["option_values"] = values
            metadata.append(question_info)

    if not question_texts:
        raise ValueError("The batch must contain at least one question.")

    def tokenize(texts):
        if any(not text.strip() for text in texts):
            raise ValueError("State, question, and option texts must be nonempty.")
        return tokenizer(
            texts,
            padding=True,
            padding_side="right",
            truncation=max_length is not None,
            max_length=max_length,
            return_tensors="pt",
        )

    states = tokenize([request.state for request in requests])
    questions = tokenize(question_texts)
    inputs = {
        "state_ids": states["input_ids"],
        "state_attention_mask": states["attention_mask"],
        "question_ids": questions["input_ids"],
        "question_attention_mask": questions["attention_mask"],
        "question_to_state": torch.tensor(question_to_state, dtype=torch.long),
        "question_kinds": question_kinds,
    }
    if option_texts:
        options = tokenize(option_texts)
        flat_ids = options["input_ids"]
        flat_attention_mask = options["attention_mask"]
        max_options = max(option_counts)
        columns = torch.arange(max_options, device=flat_ids.device)
        counts = flat_ids.new_tensor(option_counts)
        option_valid_mask = columns[None, :] < counts[:, None]

        option_shape = (len(question_texts), max_options, flat_ids.size(1))
        option_ids = flat_ids.new_full(option_shape, tokenizer.pad_token_id)
        option_attention_mask = flat_attention_mask.new_zeros(option_shape)
        # Boolean indexing visits real slots in the same question order as option_texts.
        option_ids[option_valid_mask] = flat_ids
        option_attention_mask[option_valid_mask] = flat_attention_mask
        inputs.update(
            option_ids=option_ids,
            option_attention_mask=option_attention_mask,
            option_valid_mask=option_valid_mask,
        )
    return inputs, metadata
