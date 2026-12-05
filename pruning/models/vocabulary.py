"""Embedding/output-head parameter views and tied-weight discovery."""
from __future__ import annotations


class VocabularyView:
    def __init__(self, embedding=None, head=None):
        if head is not None and head.bias is not None:
            raise ValueError("Vocabulary curvature currently requires a bias-free output head")
        self.embedding, self.head = embedding, head
        if embedding is not None and head is not None and embedding.weight is not head.weight:
            raise ValueError("A shared vocabulary block needs the same parameter object")
        self.bias = None
        self.out_features, self.in_features = self.weight.shape

    @property
    def weight(self):
        return (self.embedding if self.embedding is not None else self.head).weight

    def roles(self):
        return [(role, module) for role, module in (("embedding", self.embedding), ("head", self.head)) if module is not None]


def vocabulary_modules(model):
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    names = {id(module): name for name, module in model.named_modules()}
    if embedding.weight is head.weight:
        return {names[id(embedding)]: VocabularyView(embedding, head)}
    return {names[id(embedding)]: VocabularyView(embedding=embedding),
            names[id(head)]: VocabularyView(head=head)}
