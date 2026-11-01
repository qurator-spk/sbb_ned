from flair.embeddings import TransformerWordEmbeddings


class BertEmbeddings(TransformerWordEmbeddings):
    def __init__(
        self,
        bert_model_or_path: str = "bert-base-uncased",
        layers: str = "-1,-2,-3,-4",
        pooling_operation: str = "first",
        use_scalar_mix: bool = False,
    ):
        super().__init__(model=bert_model_or_path, layers=layers, subtoken_pooling=pooling_operation,
                         layer_mean=use_scalar_mix)


