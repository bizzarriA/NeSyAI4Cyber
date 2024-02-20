import os
import shutil
import random

def split_data(source_dir, dest_train_dir, dest_test_dir, ratio=0.7):
    # Creare le directory di destinazione se non esistono già
    os.makedirs(dest_train_dir, exist_ok=True)
    os.makedirs(dest_test_dir, exist_ok=True)

    # Cartella per i cattivi nel training set
    dest_train_bad_dir = os.path.join(dest_train_dir, "bad")
    os.makedirs(dest_train_bad_dir, exist_ok=True)

    # Cartella per i cattivi nel test set
    dest_test_bad_dir = os.path.join(dest_test_dir, "bad")
    os.makedirs(dest_test_bad_dir, exist_ok=True)

    # Iterare attraverso le classi
    for classe in os.listdir(source_dir):
        source_classe_dir = os.path.join(source_dir, classe)

        # Ottenere la lista dei file nella classe
        file_list = os.listdir(source_classe_dir)

        # Calcolare il numero di file da copiare per il training set
        num_train_files = int(len(file_list) * ratio)

        # Shuffle dei file
        random.shuffle(file_list)

        # Copiare i file nel training set
        for file_name in file_list[:num_train_files]:
            source_file_path = os.path.join(source_classe_dir, file_name)
            dest_file_path = os.path.join(dest_train_bad_dir, f"{classe}_{file_name}")
            shutil.copyfile(source_file_path, dest_file_path)

        # Copiare i file nel test set
        for file_name in file_list[num_train_files:]:
            source_file_path = os.path.join(source_classe_dir, file_name)
            dest_file_path = os.path.join(dest_test_bad_dir, f"{classe}_{file_name}")
            shutil.copyfile(source_file_path, dest_file_path)

# Esempio di utilizzo
source_directory = "../../dataset/mvtec_anomaly_detection/pill/test/"
train_directory = "../../dataset/mvtec_anomaly_detection/train"
test_directory = "../../dataset/mvtec_anomaly_detection/test"

split_data(source_directory, train_directory, test_directory, ratio=0.7)
