import mlflow
import mlflow.tensorflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Clasificacion_Defectos_Simulada")

import tensorflow as tf
from tensorflow import keras

def entrenar_modelo(learning_rate, epochs):
    with mlflow.start_run(run_name=f"lr_{learning_rate}_ep_{epochs}"):
        print(f"Run iniciado con lr={learning_rate}, epochs={epochs}")
        
        mlflow.tensorflow.autolog()  # autolog mágico
        
        (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
        x_train = (x_train.astype("float32") / 255.0)[:10000]
        y_train = keras.utils.to_categorical(y_train, 10)[:10000]
        
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(10, activation="softmax")
        ])
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
        
        model.fit(x_train, y_train, batch_size=64, epochs=epochs, verbose=0)

        final_loss, final_acc = model.evaluate(x_train, y_train, verbose=0)
        print(f"Final accuracy: {final_acc}")

# ------------------------------
# EJECUCIONES (PARTE 6 DEL LAB)
# ------------------------------

if __name__ == "__main__":
    print("--- Ejecutando Run 1 ---")
    entrenar_modelo(0.01, 3)

    print("--- Ejecutando Run 2 ---")
    entrenar_modelo(0.001, 3)

    print("--- Ejecutando Run 3 ---")
    entrenar_modelo(0.001, 10)


    # ------------------------------
    # DESAFÍO FINAL
    # ------------------------------

    if __name__ == "__main__":
        learning_rates = [0.1, 0.01, 0.001]

        for lr in learning_rates:
            print(f"--- Ejecutando run con lr={lr} ---")
            entrenar_modelo(learning_rate=lr, epochs=3)
