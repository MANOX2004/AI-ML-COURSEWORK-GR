import cv2
import torch
import numpy as np

MEAN = 0.5076050778716613
STD = 0.2551952073591815


def preprocess_face(face):

    if len(face.shape) == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    face = cv2.resize(face, (48, 48))

    face = face.astype(np.float32) / 255.0

    face = (face - MEAN) / STD

    face = torch.from_numpy(face)

    face = face.unsqueeze(0).unsqueeze(0)

    return face


if __name__ == "__main__":

    sample = np.random.randint(
        0, 256, (100, 100, 3), dtype=np.uint8
    )

    tensor = preprocess_face(sample)

    print("Preprocessing completed successfully")
    print("Original shape:", sample.shape)
    print("Processed shape:", tensor.shape)
    print("Data type:", tensor.dtype)
    print("Minimum value:", tensor.min().item())
    print("Maximum value:", tensor.max().item())