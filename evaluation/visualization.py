import matplotlib.pyplot as plt


def plot_metric_curve(
    values,
    title
):

    plt.figure(figsize=(6, 4))

    plt.plot(values)

    plt.title(title)

    plt.xlabel("Epoch")

    plt.ylabel("Metric")

    plt.grid(True)

    plt.show()