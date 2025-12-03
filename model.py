from keras import Input
from keras import backend as K
from keras.layers import (
    LSTM,
    Activation,
    Bidirectional,
    Concatenate,
    Conv1D,
    Dense,
    Dot,
    Lambda,
    Layer,
)
from keras.models import Model
from keras.optimizers.legacy import Adam


class TemporalLayer(Layer):
    def __init__(self, units=128, **kwargs):
        super(TemporalLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        with K.name_scope("temporal"):
            self.temporal_score_vec = Dense(
                input_dim, use_bias=False, name="temporal_score_vec"
            )
            self.h_t = Lambda(
                lambda x: x[:, -1, :],
                output_shape=(input_dim,),
                name="last_hidden_state",
            )
            self.temporal_score = Dot(axes=[1, 2], name="temporal_score")
            self.temporal_weight = Activation("softmax", name="temporal_weight")
            self.context_vector = Dot(axes=[1, 1], name="context_vector")
            self.temporal_output = Concatenate(name="temporal_output")
            self.temporal_vector = Dense(
                self.units, use_bias=False, activation="tanh", name="temporal_vector"
            )
            super(TemporalLayer, self).build(input_shape)

    def compute_output_shape(self, input_shape):
        return input_shape[0], self.units

    def __call__(self, inputs, training=None, **kwargs):
        return super(TemporalLayer, self).__call__(inputs, training, **kwargs)

    def call(self, inputs, training=None, **kwargs):
        score_first_part = self.temporal_score_vec(inputs)
        h_t = self.h_t(inputs)
        score = self.temporal_score([h_t, score_first_part])
        temporal_weights = self.temporal_weight(score)
        context_vector = self.context_vector([inputs, temporal_weights])
        pre_activation = self.temporal_output([context_vector, h_t])
        temporal_vector = self.temporal_vector(pre_activation)
        return temporal_vector

    def get_config(self):
        config = super(TemporalLayer, self).get_config()
        config.update({"units": self.units})
        return config


def buildModel(in_, out_):
    inputs = Input(shape=in_)
    cnn = Conv1D(filters=128, kernel_size=3, padding="same", activation="relu")(inputs)
    lstm = Bidirectional(LSTM(64, return_sequences=True))(cnn)
    temporal = TemporalLayer(32)(lstm)
    outputs = Dense(out_, activation="softmax")(temporal)
    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    return model
