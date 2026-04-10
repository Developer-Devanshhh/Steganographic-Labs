import os
import numpy as np
from keras.preprocessing import image
from tqdm import tqdm
from model import make_model
import keras.backend as K

DATA_DIR = "./tiny-imagenet-200"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

IMG_SHAPE = (64, 64)

def load_dataset_small(num_images_per_class_train=10, num_images_test=300):
    """Loads training and test datasets, from Tiny ImageNet Visual Recogition Challenge.
    """
    X_train = []
    X_test = []
    
    print("Loading training set...")
    # Create training set.
    for c in tqdm(os.listdir(TRAIN_DIR)):
        c_dir = os.path.join(TRAIN_DIR, c, 'images')
        c_imgs = os.listdir(c_dir)
        np.random.shuffle(c_imgs)
        for img_name_i in c_imgs[0:num_images_per_class_train]:
            img_i = image.load_img(os.path.join(c_dir, img_name_i), target_size=IMG_SHAPE)
            x = image.img_to_array(img_i)
            X_train.append(x)
    np.random.shuffle(X_train)
    
    print("Loading test set...")
    # Create test set.
    test_dir = os.path.join(TEST_DIR, 'images')
    test_imgs = os.listdir(test_dir)
    np.random.shuffle(test_imgs)
    for img_name_i in tqdm(test_imgs[0:num_images_test]):
        img_i = image.load_img(os.path.join(test_dir, img_name_i), target_size=IMG_SHAPE)
        x = image.img_to_array(img_i)
        X_test.append(x)

    # Return train and test data as numpy arrays.
    return np.array(X_train), np.array(X_test)

def lr_schedule(epoch_idx):
    if epoch_idx < 200:
        return 0.001
    elif epoch_idx < 400:
        return 0.0003
    elif epoch_idx < 600:
        return 0.0001
    else:
        return 0.00003

def train(epochs=100, lr=0.001):
    X_train_orig, X_test_orig = load_dataset_small()

    # Normalize image vectors.
    X_train = X_train_orig/255.
    X_test = X_test_orig/255.

    print ("Number of training examples = " + str(X_train.shape[0]))
    print ("Number of test examples = " + str(X_test.shape[0]))
    print ("X_train shape: " + str(X_train.shape))
    
    perm = np.random.permutation(X_train.shape[0])
    X_train = X_train[perm]

    input_S = X_train[:X_train.shape[0] // 2]
    input_C = X_train[X_train.shape[0] // 2:]
        
    BATCH_SIZE = 8

    encoder_model, reveal_model, autoencoder_model = make_model(input_S.shape[1:])
    
    autoencoder_model.optimizer.learning_rate = lr
    reveal_model.optimizer.learning_rate = lr
    m = input_S.shape[0]
    loss_history = []

    for epoch in range(epochs):

        np.random.shuffle(input_S)
        np.random.shuffle(input_C)
        t = tqdm(range(0, input_S.shape[0], BATCH_SIZE),mininterval=0)

        ae_loss = []
        rev_loss = []

        i = 0

        for idx in t:
            
            batch_S = input_S[idx:min(idx + BATCH_SIZE, m)]
            batch_C = input_C[idx:min(idx + BATCH_SIZE, m)]

            perm = np.random.permutation(len(batch_S))
            batch_S = batch_S[perm]
            batch_C = batch_C[perm]
            
            aeLoss = autoencoder_model.train_on_batch(
                x=[batch_S, batch_C],
                y=np.concatenate((batch_S, batch_C), axis=3)
            )
            ae_loss.append(aeLoss)

            C_prime = encoder_model([batch_S, batch_C], training=False)
            revLoss = reveal_model.train_on_batch(x=C_prime, y=batch_S)
            rev_loss.append(revLoss)
            
            i = idx
            t.set_description('Epoch {} | Batch: {:3} of {}. Loss AE {:10.4f} | Loss Rev {:10.4f} | lr {}'.format(epoch + 1, i, m, np.mean(ae_loss), np.mean(rev_loss), lr ))
            

        lr = lr_schedule(epoch + 1)

        autoencoder_model.optimizer.learning_rate.assign(lr)
        reveal_model.optimizer.learning_rate.assign(lr)

        mean_ae_loss = np.mean(ae_loss)
        loss_history.append(mean_ae_loss)

    autoencoder_model.save_weights('./model_weights.weights.h5')
    autoencoder_model.save("model.h5")
    print("Training finished.")
    return loss_history, autoencoder_model

if __name__ == "__main__":
    train(epochs=450)
