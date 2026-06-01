import os


def create_directory(path):

    if not os.path.exists(path):

        os.makedirs(path)


def list_files(path):

    return sorted(

        os.listdir(path)

    )