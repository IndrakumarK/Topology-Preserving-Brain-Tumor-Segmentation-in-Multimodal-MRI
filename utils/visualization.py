import matplotlib.pyplot as plt


def visualize_prediction(

    image,
    prediction,
    target

):

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Input MRI")

    plt.subplot(1, 3, 2)
    plt.imshow(prediction)
    plt.title("Prediction")

    plt.subplot(1, 3, 3)
    plt.imshow(target)
    plt.title("Ground Truth")

    plt.show()