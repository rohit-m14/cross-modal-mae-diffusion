from torchmetrics import Metric

class CustomMetric(Metric):
    def __init__(self):
        super().__init__()

    def update(self, preds, targets):
        pass

    def compute(self):
        pass