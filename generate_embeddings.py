import os
import cv2
import numpy as np
import pickle
from keras_facenet import FaceNet

def generate_embeddings():

    embedder = FaceNet()
    dataset_path = "dataset"

    embeddings = []
    labels = []

    for person in os.listdir(dataset_path):

        person_path = os.path.join(dataset_path, person)

        for img_name in os.listdir(person_path):

            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (160,160))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = np.expand_dims(img, axis=0)
            embedding = embedder.embeddings(img)[0]

            embeddings.append(embedding)
            labels.append(person)

    data = {
        "embeddings": embeddings,
        "labels": labels
    }

    with open("embeddings.pkl", "wb") as f:
        pickle.dump(data, f)

    print(" Embeddings generated successfully")


if __name__ == "__main__":
    generate_embeddings()