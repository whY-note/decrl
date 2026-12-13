from importlib.resources import files
import argparse

from transformers import AutoTokenizer

def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(files("minimind.model")), local_files_only=True)

def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number