"""Transforms for configurable RGB or grayscale image datasets."""

from collections.abc import Sequence

from torchvision import transforms


def get_image_transform(
    image_size: int | Sequence[int] = 128,
    image_channels: int = 3,
) -> transforms.Compose:
    """Resize images, set channel count, and convert them to tensors."""
    if isinstance(image_size, int):
        size = (image_size, image_size)
    else:
        size = tuple(int(value) for value in image_size)
        if len(size) != 2:
            raise ValueError("image_size must be an int or a two-item sequence")
    steps = [transforms.Resize(size)]
    if image_channels == 1:
        steps.append(transforms.Grayscale(num_output_channels=1))
    elif image_channels != 3:
        raise ValueError("image_channels must be 1 or 3")
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)
