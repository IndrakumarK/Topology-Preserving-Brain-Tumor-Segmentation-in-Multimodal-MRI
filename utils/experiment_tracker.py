class ExperimentTracker:

    def __init__(self):

        self.results = []

    def log_result(

        self,
        experiment_name,
        metrics

    ):

        self.results.append({

            "experiment":
            experiment_name,

            "metrics":
            metrics
        })