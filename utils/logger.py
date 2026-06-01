import logging


def get_logger(log_file):

    logger = logging.getLogger("NTMN")

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(

        "%(asctime)s - %(message)s"

    )

    file_handler = logging.FileHandler(log_file)

    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger