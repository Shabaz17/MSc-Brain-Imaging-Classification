import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf

PATH = r"D:\MSc Project\brain_tumor_runs\20261105_001054_076405\best_model.keras"
m = tf.keras.models.load_model(PATH)
print("input:", m.input_shape, "output:", m.output_shape)
print("top-level layers:", [l.name for l in m.layers][:15])
m.summary(show_trainable=False)