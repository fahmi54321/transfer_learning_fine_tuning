# Downloading nad becoming one with the data.

# https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_10_percent.zip

# Get data (10% if 10 food class from food101) - https://www.kaggle.com/datasets/dansbecker/food-101
import zipfile
import wget

# Download the data

url = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_10_percent.zip"
wget.download(url, '10_food_classes_10_percent.zip') 

# Unzip the download file
zip_ref = zipfile.ZipFile("10_food_classes_10_percent.zip")
zip_ref.extractall()
zip_ref.close()

# How many images in each folder?

import os
import tensorflow as tf

# Walk through 10 percent data directory and list number of files
for dirpath, dirnames, filenames in os.walk("10_food_classes_10_percent"):
    print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")
   
print(os.listdir("10_food_classes_10_percent"))

# Creating data loaders (preparing the data)

# Setup data inputs

from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

IMAGE_SHAPE = (224, 224)
BATCH_SIZE = 32

train_dir = "10_food_classes_10_percent/train/"
test_dir = "10_food_classes_10_percent/test/"

# train_datagen = ImageDataGenerator(rescale=1/255.)
# test_datagen = ImageDataGenerator(rescale=1/255.)

train_data_10_percent = image_dataset_from_directory(directory=train_dir,
                                                     image_size=IMAGE_SHAPE,
                                                     label_mode="categorical", # what type are the labels?
                                                     batch_size=32) # batch_size is 32 by default, this is generally a good number
test_data = image_dataset_from_directory(directory=test_dir,
                                                    image_size=IMAGE_SHAPE,
                                                    label_mode="categorical")

train_data_10_percent
train_data_10_percent.class_names

for images, labels in train_data_10_percent.take(1):
    print(images,labels)

base_model= EfficientNetB0(include_top=False)
base_model.trainable = False


inputs = tf.keras.layers.Input(shape=(224, 224, 3), name="input_layer")

# x = tf.keras.experimental.preprocessing.Rescaling(1./255)(inputs)

x = base_model(inputs)
print(f"Shape after passing inputs through base model: {x.shape}")

x = GlobalAveragePooling2D(name="global_average_pooling_layer")(x)
print(f"Shape after GlobalAveragePooling2D: {x.shape}")

outputs = Dense(10, activation="softmax", name="output_layer")(x)

model_0 = tf.keras.Model(inputs, outputs)

model_0.compile(loss=CategoricalCrossentropy(),
              optimizer=Adam(),
              metrics=["accuracy"])

import datetime

def create_tensorboard_callback(dir_name, experiment_name):
    log_dir = dir_name + "/" + experiment_name + "/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir)
    print(f"Saving TensorBoard log files to: {log_dir}")
    return tensorboard_callback


history_10_percent =  model_0.fit(train_data_10_percent,
                      epochs=5,
                      steps_per_epoch=len(train_data_10_percent),
                      validation_data=test_data,
                      validation_steps=int(0.25 * len(test_data)),
                      callbacks = [create_tensorboard_callback(dir_name="transfer_learning", experiment_name="10_percent_feature_extraction")])

model_0.evaluate(test_data)

for layer_number, layer in enumerate(base_model.layers):
    print(layer_number, layer.name)


base_model_summary = base_model.summary()

model_0.summary()

import matplotlib.pyplot as plt

def plot_loss_curves(history):
    """
    Returns separate loss curves for training and validation metrices

    """
    
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    
    epochs = range(len(history.history["loss"])) # How many epochs did we run for?
    
    # Plot loss
    plt.plot(epochs, loss, label="training_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.title("loss")
    plt.xlabel("epochs")
    plt.legend()
    
    # Plot accuracy
    plt.figure()
    plt.plot(epochs, accuracy, label="training_accuracy")
    plt.plot(epochs, val_accuracy, label="val_accuracy")
    plt.title("accuracy")
    plt.xlabel("epochs")
    plt.legend()
    
    plt.show()

plot_loss_curves(history_10_percent)


# Define the input shape 
input_shape = (1,4,4,3)
# input_shape = (1,7,7,1280)

# Create a random tensor
tf.random.set_seed(42)
input_tensor = tf.random.normal(input_shape)
print(f"Random input tensor: \n {input_tensor}\n")

# Pass the random tensor through a global average pooling 2D layer
global_average_pooled_tensor = GlobalAveragePooling2D()(input_tensor)
print(f"2D global average pooled random tensor: \n {global_average_pooled_tensor}\n")

# Check the shape of the different tensors
print(f"shape of input tensor: {input_tensor.shape}")
print(f"shape of Global Average Pooling 2D tensor: {global_average_pooled_tensor.shape}")

# Let's replicate the GlobalAveragePool2D layer
tf.reduce_mean(input_tensor, axis=[1,2])

import os

# https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_1_percent.zip


# Download the data

url = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_1_percent.zip"
wget.download(url, 'pizza_steak.zip') 

# Unzip the download file
zip_ref = zipfile.ZipFile("10_food_classes_1_percent.zip")
zip_ref.extractall()
zip_ref.close()

# How many images in each folder?


train_dir_1_percent = "10_food_classes_1_percent/train/"
test_dir = "10_food_classes_1_percent/test/"

# Walk through 10 percent data directory and list number of files
for dirpath, dirnames, filenames in os.walk("10_food_classes_1_percent"):
    print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")
   
print(os.listdir("10_food_classes_1_percent"))

# Setup data loaders

IMAGE_SIZE = (224, 224)

from tensorflow.keras.preprocessing import image_dataset_from_directory


train_data_1_percent = image_dataset_from_directory(directory=train_dir_1_percent,
                                                     image_size=IMAGE_SIZE,
                                                     label_mode="categorical", # what type are the labels?
                                                     batch_size=32) # batch_size is 32 by default, this is generally a good number
test_data = image_dataset_from_directory(directory=test_dir,
                                                    image_size=IMAGE_SIZE,
                                                    label_mode="categorical")

# Adding data augmentation right into the model
# https://www.tensorflow.org/tutorials/images/data_augmentation
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Resizing, Rescaling, RandomFlip, RandomRotation, RandomZoom, RandomHeight, RandomWidth, Rescaling, Resizing

# Create data augmentation stage with horizontal flipping, rotations, zoom, etc

data_augmentation = keras.Sequential([
       RandomFlip(mode="horizontal"),
       RandomRotation(0.2),
       RandomZoom(0.2),
       RandomHeight(0.2),
       RandomWidth(0.2),
       Resizing(224,224)
       # Rescaling(1./255) # Keep for models like ResNet50V2 but EfficientNet's having rescaling built-in
    ], name="data_augmentation")

# Visualize our data augmentation layer (and see what happens to our data)

# View a random image and compare it to its augmented version

# View a random image
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
import random

target_class = random.choice(train_data_1_percent.class_names) # choose a random class
target_dir = "10_food_classes_1_percent/train/" + target_class # create the target directory
random_image = random.choice(os.listdir(target_dir)) # choose a random image from target directory
random_image_path = target_dir + "/" + random_image # create the choosen random image path

# Plot the random image (original)
img = mpimg.imread(random_image_path) # read in the chosen target image

plt.imshow(tf.squeeze(img)) # plot the target image
plt.title(f"Original random image from class: {target_class}")
plt.axis(False); # turn off the axes
plt.show()


# Augment the image
img = tf.image.resize(img, [224, 224])  
img = tf.expand_dims(img, axis=0) 

augmented_img = data_augmentation(img, training=True)
plt.figure()
plt.imshow(tf.squeeze(augmented_img/255.)) # requires normalization after augmentation
plt.title(f"Augmented random image from class: {target_class}")
plt.axis(False);

plt.show()

# parameter training=True is passed to a data augmentation model. This is because data augmentation is only intended to work during training and not testing.


# Model 1: Feature extraction transfer learning on 1% of the data with data augmentation

from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

# Setup input shape and base model, freezing the base model layers

input_shape = (224, 224, 3)
base_model = EfficientNetB0(include_top=False, input_shape=input_shape)
base_model.trainable = False

# create input layer
inputs = Input(shape=input_shape, name="input_layer")

inputs.shape

# Add in data augemtation Sequential model as a layer
x = data_augmentation(inputs)


# Give base_model the inputs (after augmentation) and don't train it
x = base_model(x, training=False)

# Pool output features of the base model
x = GlobalAveragePooling2D(name="global_average_layer")(x)

# Put a dense layer on as the output 
outputs = Dense(10, activation="softmax", name="output_layer")(x)

# Make a model using the inpouts and outputs
model_1 = Model(inputs, outputs)

model_1.compile(loss=CategoricalCrossentropy(),
              optimizer=Adam(),
              metrics=["accuracy"])


import datetime

def create_tensorboard_callback(dir_name, experiment_name):
    log_dir = dir_name + "/" + experiment_name + "/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir)
    print(f"Saving TensorBoard log files to: {log_dir}")
    return tensorboard_callback


history_1_percent =  model_1.fit(train_data_1_percent,
                      epochs=5,
                      steps_per_epoch=len(train_data_1_percent),
                      validation_data=test_data,
                      validation_steps=int(0.25 * len(test_data)),
                      callbacks = [create_tensorboard_callback(dir_name="transfer_learning", experiment_name="1_percent_feature_extraction")])


model_1.summary()


# Evaluate on the full test dataset
results_1_percent_data_aug = model_1.evaluate(test_data)
results_1_percent_data_aug

# How do the model with 1 percent of the data augmentation loss curves look? 
def plot_loss_curves(history):
    """
    Returns separate loss curves for training and validation metrices

    """
    
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    
    epochs = range(len(history.history["loss"])) # How many epochs did we run for?
    
    # Plot loss
    plt.plot(epochs, loss, label="training_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.title("loss")
    plt.xlabel("epochs")
    plt.legend()
    
    # Plot accuracy
    plt.figure()
    plt.plot(epochs, accuracy, label="training_accuracy")
    plt.plot(epochs, val_accuracy, label="val_accuracy")
    plt.title("accuracy")
    plt.xlabel("epochs")
    plt.legend()
    
    plt.show()
    
plot_loss_curves(history_1_percent) 

# Model 2: feature extraction transfer learning model with 10 percent of data and data augmentation

# Get 10 percent of data

import zipfile
import wget

# Download the data

#url = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_10_percent.zip"
wget.download(url, '10_food_classes_10_percent.zip') 

# Unzip the download file
zip_ref = zipfile.ZipFile("10_food_classes_10_percent.zip")
zip_ref.extractall()
zip_ref.close()


# How many images are in our directories?

import os

# Walk through 10 percent data directory and list number of files
for dirpath, dirnames, filenames in os.walk("10_food_classes_10_percent"):
    print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")
   
print(os.listdir("10_food_classes_10_percent"))

# Set data inputs

import tensorflow as tf

train_dir_10_percent = "10_food_classes_10_percent/train/"
test_dir = "10_food_classes_10_percent/test/"

# Setup data loaders

IMAGE_SIZE = (224, 224)

from tensorflow.keras.preprocessing import image_dataset_from_directory


train_data_10_percent = image_dataset_from_directory(directory=train_dir_10_percent,
                                                     image_size=IMAGE_SIZE,
                                                     label_mode="categorical", # what type are the labels?
                                                     batch_size=32) # batch_size is 32 by default, this is generally a good number
test_data = image_dataset_from_directory(directory=test_dir,
                                                    image_size=IMAGE_SIZE,
                                                    label_mode="categorical")

# Create model 2 with data augmentation built in

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Resizing, Rescaling, RandomFlip, RandomRotation, RandomZoom, RandomHeight, RandomWidth, Rescaling, Resizing

data_augmentation = keras.Sequential([
       RandomFlip(mode="horizontal"),
       RandomRotation(0.2),
       RandomZoom(0.2),
       RandomHeight(0.2),
       RandomWidth(0.2),
       Resizing(224,224)
       # Rescaling(1./255) # Keep for models like ResNet50V2 but EfficientNet's having rescaling built-in
    ], name="data_augmentation")

# Setup the input shape to our model
input_shape = (224, 224, 3)


from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

# Create a frozen base model (also called the backbone)
base_model = EfficientNetB0(include_top=False, input_shape=input_shape)
base_model.trainable = False

# create the input and outputs (including the layers in between )
inputs = Input(shape=input_shape, name="input_layer")
x = data_augmentation(inputs) # augment our training images (augmentation doesn't occur on test data)
x = base_model(x, training=False) # pass augmented images to base model but keep it in inference model, this also insures batchroom layers don't get updated 
x = GlobalAveragePooling2D(name="global_average_layer")(x)
outputs = Dense(10, activation="softmax", name="output_layer")(x)

base_model.summary()

# Make a model using the inpouts and outputs
model_2 = Model(inputs, outputs)

# Compile
model_2.compile(loss=CategoricalCrossentropy(),
              optimizer=Adam(),
              metrics=["accuracy"])

model_2.summary()

# Creating a ModelCheckpoint callback

# Set checkpoint path
checkpoint_path = "ten_percent_model_checkpoints_weights/checkpoint.weights.h5"

# Create a ModelCheckpoint callback that saves the model's weights only
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                        save_weights_only=True,
                                                        save_best_only=False,
                                                        save_freq="epoch", # save every epoch
                                                        verbose=1)


# Fit model 2 passing in the ModelCheckpoint callback

# Fit the model saving checkpoints every epoch

initial_epochs = 5

import datetime

def create_tensorboard_callback(dir_name, experiment_name):
    log_dir = dir_name + "/" + experiment_name + "/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir)
    print(f"Saving TensorBoard log files to: {log_dir}")
    return tensorboard_callback

model_2.summary()


history_10_percent_data_aug =  model_2.fit(train_data_10_percent,
                      epochs=initial_epochs,
                      steps_per_epoch=len(train_data_10_percent),
                      validation_data=test_data,
                      validation_steps=int(0.25 * len(test_data)),
                      callbacks = [create_tensorboard_callback(dir_name="transfer_learning", experiment_name="10_percent_feature_extraction"),
                                   checkpoint_callback])

# What were model_0 results?
model_0.evaluate(test_data)

results_10_persent_data_aug = model_2.evaluate(test_data)
results_10_persent_data_aug

# Plot model loss curves
plot_loss_curves(history_10_percent_data_aug)

# Loading in checkpointed weights

# Load in saved model weights and evaluate model
model_2.load_weights(checkpoint_path)

# Evaluate model_2 with loaded weights
loaded_weights_model_results = model_2.evaluate(test_data)

results_10_persent_data_aug == loaded_weights_model_results

results_10_persent_data_aug, loaded_weights_model_results

# Check to see if loaded model results are very close to our previous non-loaded model results
import numpy as np
np.isclose(np.array(results_10_persent_data_aug), np.array(loaded_weights_model_results))

# Check the difference between the two results
print(np.array(results_10_persent_data_aug) - np.array(loaded_weights_model_results))

# Model 3: Fine-tuning an existing model on 10 percent of the data

# Layers in loaded model
model_2.layers

# Are these layers trainable?
for layer in model_2.layers:
    print(layer, layer.trainable)

# What layers are in our base_model (EfficientNetB0) and are they trainable?
for i, layer in enumerate(model_2.layers[2].layers):
    print(i, layer.name, layer.trainable)


# How many trainable variables are in our base model?
print(len(model_2.layers[2].trainable_variables))

# To begin fine-tuning, let's start by setting the last 10 layers of our base_model.trainable = True
base_model.trainable = True

# Freeze all layers except for the last 10
for layer in base_model.layers[:-10]:
    layer.trainable = False
    
for layer in base_model.layers[:-10]:
    print(layer.name)

# Recompile (we have recompile our models every time we make a change)
model_2.compile(loss=CategoricalCrossentropy(),
              optimizer=Adam(learning_rate = 0.0001), # when fine-tuning you typically want to lower the learning rate by 10x
              metrics=["accuracy"])



# Check which layers are tunable (trainable)
for layer_number, layer in enumerate(model_2.layers[2].layers):
    print(layer_number, layer.name, layer.trainable)

# Now we've unfrozen some of the layers closer to the top, how many trainable variables are there?
print(len(model_2.trainable_variables))

model_2.trainable_variables


# Fine tune for another 5 epochs
fine_tune_epochs = initial_epochs + 5

# Refit the model (same as model_2 except with more trainabe layers)
history_fine_10_percent_data_aug =  model_2.fit(train_data_10_percent,
                      epochs=fine_tune_epochs,
                      validation_data=test_data,
                      validation_steps=int(0.25 * len(test_data)),
                      initial_epoch=history_10_percent_data_aug.epoch[-1], # start training from previous last epoch
                      callbacks = [create_tensorboard_callback(dir_name="transfer_learning", experiment_name="10_percent_fine_tune_last_10")])

# Evaluate the fine-tuned model (model_3 which is actually model_2 fine-tuned for another 5 epochs)
results_fine_tune_10_percent = model_2.evaluate(test_data)

results_fine_tune_10_percent

results_10_persent_data_aug

# Check out the loss curves of our fine-tuned model
plot_loss_curves(history_fine_10_percent_data_aug)

# Let's create a function to compare training histories
def compare_historys(original_history, new_history, initial_epochs=5):
    """
    Compares two TensorFlow History objects.
    """
    
    # Get original history measurements
    acc= original_history.history["accuracy"]
    loss = original_history.history["loss"]
    
    val_acc= original_history.history["val_accuracy"]
    val_loss = original_history.history["val_loss"]
    
    # Combine original history metrics with new_history metrics
    total_acc= acc + new_history.history["accuracy"]
    total_loss = loss + new_history.history["loss"]
    
    total_val_acc= val_acc + new_history.history["val_accuracy"]
    total_val_loss = val_loss + new_history.history["val_loss"]
    
    # Make Plot for accuracy
    
    # Plot accuracy
    plt.figure(figsize=(8,8))
    plt.subplot(2, 1, 1)
    plt.plot(total_acc, label="Training Accuracy")
    plt.plot(total_val_acc, label="Val Accuracy")
    plt.plot([initial_epochs-1, initial_epochs-1], plt.ylim(), label="Start Fine Tuning")
    plt.legend(loc="lower right")
    plt.title("Training and Validation Accuracy")
    
    # Make Plot for loss
    
    # Plot accuracy
    plt.figure(figsize=(8,8))
    plt.subplot(2, 1, 2)
    plt.plot(total_loss, label="Training Loss")
    plt.plot(total_val_loss, label="Val Loss")
    plt.plot([initial_epochs-1, initial_epochs-1], plt.ylim(), label="Start Fine Tuning")
    plt.legend(loc="upper right")
    plt.title("Training and Validation Loss")
    
    plt.show()


compare_historys(history_10_percent_data_aug, history_fine_10_percent_data_aug,initial_epochs=5)

# Model 4: Fine-tuning and existing model on all of the data

# Download and unzip 10 classes of Food101 data with all images

#import zipfile
#import wget


url = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_all_data.zip"
wget.download(url, '10_food_classes_all_data.zip') 

zip_ref = zipfile.ZipFile("10_food_classes_all_data.zip")
zip_ref.extractall()
zip_ref.close()


# Setup training and test dir

train_dir_all_data = "10_food_classes_all_data/train/"
test_dir = "10_food_classes_all_data/test/"


# How many images are we working with now?

import os

# Walk through 10 percent data directory and list number of files
for dirpath, dirnames, filenames in os.walk("10_food_classes_all_data"):
    print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")
   
print(os.listdir("10_food_classes_all_data"))

# Setup data inputs

IMAGE_SIZE = (224, 224)

from tensorflow.keras.preprocessing import image_dataset_from_directory


train_data_10_classes_full = image_dataset_from_directory(directory=train_dir_all_data,
                                                     image_size=IMAGE_SIZE,
                                                     label_mode="categorical", 
                                                     batch_size=32)
test_data = image_dataset_from_directory(directory=test_dir,
                                                    image_size=IMAGE_SIZE,
                                                    label_mode="categorical",
                                                    batch_size=32)

# Evaluate model 2 (this is the fine-tuned on 10 percent of data version)
model_2.evaluate(test_data)

results_fine_tune_10_percent

# Load weights from checkpoint, that way we can fine-tune from the same stage the 10 percent data model was fine-tuned from 
model_2.load_weights(checkpoint_path)

# Let's evaluate model_2 now
model_2.evaluate(test_data)

# Check to see if our model_2 has been reverted back to feature extraction results
results_10_persent_data_aug

# Check which layers are tunable in the whole model
for layer_number, layer in enumerate(model_2.layers):
    print(layer_number, layer.name, layer.trainable)


# Let's drill into our base_model (efficientnetb0) and see what layers are trainable
for layer_number, layer in enumerate(model_2.layers[2].layers):
    print(layer_number, layer.name, layer.trainable)

# Compile
model_2.compile(loss=CategoricalCrossentropy(),
              optimizer=Adam(learning_rate = 0.0001),
              metrics=["accuracy"])

# Continue to train and fine-tune the model to our data (100% of training data)

fine_tune_epochs = initial_epochs + 5
history_fine_10_classes_full =  model_2.fit(train_data_10_classes_full,
                      epochs=fine_tune_epochs,
                      validation_data=test_data,
                      validation_steps=int(0.25 * len(test_data)),
                      initial_epoch=history_10_percent_data_aug.epoch[-1],
                      callbacks = [create_tensorboard_callback(dir_name="transfer_learning", experiment_name="full_10_classes_fine_tune_last_10")])


# Let's evaluate on all of the test data
results_fine_tune_all_data = model_2.evaluate(test_data)


# How did fine-tuning go with more data?
compare_historys(original_history=history_10_percent_data_aug, 
                 new_history= history_fine_10_classes_full,
                 initial_epochs=5)

# save model
model_2.save('food_model_transfer_learning_fine_tuning_efficientnet_model.keras')











