class MetricsLogger:

    def __init__(self):

        self.history = {

            "loss": [],
            "DSC": [],
            "IoU": [],
            "HD": [],
            "ASSD": []

        }

    def update(

        self,
        metric_name,
        value

    ):

        self.history[metric_name].append(value)