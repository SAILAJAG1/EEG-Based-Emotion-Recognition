import tensorflow as tf
from tensorflow.keras import layers, models


def build_dl_model(
    arch: str = "LGN_Hybrid",
    seq_len: int = 30,
    n_features: int = 15,
    n_classes: int = 3,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """
    Constructs Keras models from Chapter 5 over (seq_len=30, n_features=15) trial sequences:
      - 'DNN': Static feed-forward baseline applied time-distributed per window
      - 'EEGNet': Compact spatial-temporal CNN baseline adapted to 15D ROI sequences
      - 'LSTM_128': Two-layer LSTM (128 units) + Dropout(0.3) + Dense(64, ReLU)
      - 'GRU_128': Two-layer GRU (128 units) + Dropout(0.3) + Dense(64, ReLU)
      - 'LGN_No_BN': Parallel LSTM-128 + GRU-128 + Dropout(0.3) without BatchNorm
      - 'LGN_No_Dropout': Parallel LSTM-128 + GRU-128 + BatchNorm without Dropout
      - 'LGN_Hybrid': Proposed Parallel LSTM-128 + GRU-128 + BatchNorm + Dropout(0.3) + Dense(64, ReLU)
    """
    inputs = layers.Input(shape=(seq_len, n_features), name="roi_sequence_input")

    if arch == "DNN":
        x = layers.TimeDistributed(layers.Dense(128, activation="relu"))(inputs)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.TimeDistributed(layers.Dense(64, activation="relu"))(x)
        x = layers.Dropout(dropout_rate)(x)
        outputs = layers.TimeDistributed(layers.Dense(n_classes, activation="softmax"))(x)

    elif arch == "EEGNet":
        x = layers.Conv1D(32, kernel_size=3, padding="same", use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv1D(64, kernel_size=3, padding="same", activation="elu", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)
        outputs = layers.TimeDistributed(layers.Dense(n_classes, activation="softmax"))(x)

    elif arch == "LSTM_128":
        x = layers.LSTM(128, return_sequences=True)(inputs)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.LSTM(128, return_sequences=True)(x)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.TimeDistributed(layers.Dense(64, activation="relu"))(x)
        outputs = layers.TimeDistributed(layers.Dense(n_classes, activation="softmax"))(x)

    elif arch == "GRU_128":
        x = layers.GRU(128, return_sequences=True)(inputs)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.GRU(128, return_sequences=True)(x)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.TimeDistributed(layers.Dense(64, activation="relu"))(x)
        outputs = layers.TimeDistributed(layers.Dense(n_classes, activation="softmax"))(x)

    elif arch in {"LGN_Hybrid", "LGN_No_BN", "LGN_No_Dropout"}:
        use_bn = arch != "LGN_No_BN"
        use_do = arch != "LGN_No_Dropout"

        # Parallel Branch A: LSTM (128 units)
        b_lstm = layers.LSTM(128, return_sequences=True, name="lstm_128")(inputs)
        if use_bn:
            b_lstm = layers.BatchNormalization()(b_lstm)
        if use_do:
            b_lstm = layers.Dropout(dropout_rate)(b_lstm)

        # Parallel Branch B: GRU (128 units)
        b_gru = layers.GRU(128, return_sequences=True, name="gru_128")(inputs)
        if use_bn:
            b_gru = layers.BatchNormalization()(b_gru)
        if use_do:
            b_gru = layers.Dropout(dropout_rate)(b_gru)

        # Feature fusion & dense abstraction
        fused = layers.Concatenate(name="temporal_fusion")([b_lstm, b_gru])
        if use_bn:
            fused = layers.BatchNormalization()(fused)
        if use_do:
            fused = layers.Dropout(dropout_rate)(fused)

        x = layers.TimeDistributed(layers.Dense(64, activation="relu"), name="dense_64_relu")(fused)
        if use_bn:
            x = layers.BatchNormalization()(x)
        if use_do:
            x = layers.Dropout(dropout_rate)(x)
        outputs = layers.TimeDistributed(layers.Dense(n_classes, activation="softmax"), name="valence_softmax")(x)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    model = models.Model(inputs=inputs, outputs=outputs, name=arch)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lgn_hybrid(seq_len: int = 30, n_features: int = 15, n_classes: int = 3, dropout_rate: float = 0.3) -> tf.keras.Model:
    return build_dl_model("LGN_Hybrid", seq_len=seq_len, n_features=n_features, n_classes=n_classes, dropout_rate=dropout_rate)
