from src.matrix_lib import *
from src.activations import *

class LSTM:
    def __init__(self, input_size, hidden_size, output_size):
        self.h_size = hidden_size
        self.i_size = input_size
        self.o_size = output_size

        # W contains weights for f, i, g, o gates concatenated vertically
        # Each gate has shape (hidden_size, input_size + hidden_size)
        self.W = random_lstm_gate_matrix(hidden_size, input_size)
        self.b = create_matrix(4 * hidden_size, 1)

        # Output weights
        self.Why = random_matrix(output_size, hidden_size)
        self.by = create_matrix(output_size, 1)

        self.params = [self.W, self.b, self.Why, self.by]

    def forward(self, inputs):
        # inputs is a list of column vectors [[x1], [x2], ...]
        self.last_inputs = inputs
        h = create_matrix(self.h_size, 1)
        c = create_matrix(self.h_size, 1)

        self.hs = {-1: h}
        self.cs = {-1: c}
        self.zs = {}
        self.gates = {}
        self.combined = {}

        for t in range(len(inputs)):
            x = inputs[t]
            # Concatenate x and h_prev
            comb = x + self.hs[t - 1]
            self.combined[t] = comb

            z = mat_add(mat_mul(self.W, comb), self.b)
            self.zs[t] = z

            f = apply_func(z[0:self.h_size], sigmoid)
            i = apply_func(z[self.h_size:2 * self.h_size], sigmoid)
            g = apply_func(z[2 * self.h_size:3 * self.h_size], tanh)
            o = apply_func(z[3 * self.h_size:4 * self.h_size], sigmoid)

            self.gates[t] = (f, i, g, o)

            # c_t = f_t * c_{t-1} + i_t * g_t
            c = mat_add(
                mat_elem_mul(f, self.cs[t - 1]),
                mat_elem_mul(i, g)
            )

            # h_t = o_t * tanh(c_t)
            h = mat_elem_mul(o, apply_func(c, tanh))

            self.hs[t] = h
            self.cs[t] = c

        # Final output from the last hidden state
        y = mat_add(mat_mul(self.Why, h), self.by)
        return y

    def backward(self, dy):
        # dy is dLoss/dy
        dW = create_matrix(len(self.W), len(self.W[0]))
        db = create_matrix(len(self.b), len(self.b[0]))
        
        T = len(self.last_inputs)
        h_last = self.hs[T - 1]

        dWhy = mat_mul(dy, mat_transpose(h_last))
        dby = dy

        dh_next = mat_mul(mat_transpose(self.Why), dy)
        dc_next = create_matrix(self.h_size, 1)

        for t in reversed(range(T)):
            f, i, g, o = self.gates[t]
            c = self.cs[t]
            c_prev = self.cs[t - 1]
            
            tanh_c = apply_func(c, tanh)

            # Gradient of loss w.r.t h_t
            dh = dh_next # In this many-to-one, dh only comes from dy at the last step, then backprops
            
            # Gradient of h = o * tanh(c)
            do = mat_elem_mul(dh, tanh_c)
            do_z = mat_elem_mul(do, apply_func(self.zs[t][3 * self.h_size:4 * self.h_size], sigmoid_der))

            # Gradient of c_t
            dc = mat_add(
                mat_elem_mul(mat_elem_mul(dh, o), apply_func(c, tanh_der)),
                dc_next
            )

            df = mat_elem_mul(dc, c_prev)
            df_z = mat_elem_mul(df, apply_func(self.zs[t][0:self.h_size], sigmoid_der))

            di = mat_elem_mul(dc, g)
            di_z = mat_elem_mul(di, apply_func(self.zs[t][self.h_size:2 * self.h_size], sigmoid_der))

            dg = mat_elem_mul(dc, i)
            dg_z = mat_elem_mul(dg, apply_func(self.zs[t][2 * self.h_size:3 * self.h_size], tanh_der))

            # Stack gate gradients
            dz = df_z + di_z + dg_z + do_z

            dW = mat_add(dW, mat_mul(dz, mat_transpose(self.combined[t])))
            db = mat_add(db, dz)

            # Gradient w.r.t combined [x, h_prev]
            dz_comb = mat_mul(mat_transpose(self.W), dz)
            
            # dh_prev is the second part of dz_comb
            dh_next = dz_comb[self.i_size:]
            # dc_prev is f * dc_t
            dc_next = mat_elem_mul(dc, f)

        return [dW, db, dWhy, dby]
