// Package dqn has a small neural network and a Deep Q-Network agent.
// It uses only the Go standard library.
package dqn

import (
	"math"
	"math/rand/v2"
)

// Net is a simple neural network (MLP): layers of numbers with ReLU
// between them. The last layer has no ReLU. It gives one Q value per action.
type Net struct {
	Sizes []int
	W     [][]float64 // W[l][j*in+i]: weight from input i to output j
	B     [][]float64

	gW, gB         [][]float64 // gradients
	mW, vW, mB, vB [][]float64 // Adam memory
	t              int

	acts   [][]float64 // acts[0] = input, acts[l+1] = output of layer l
	deltas [][]float64
}

// NewNet makes a network. sizes = [inputs, hidden..., outputs].
// Start weights are random (He start).
func NewNet(sizes []int, rng *rand.Rand) *Net {
	L := len(sizes) - 1
	n := &Net{Sizes: append([]int(nil), sizes...)}
	mk := func() [][]float64 { return make([][]float64, L) }
	n.W, n.B, n.gW, n.gB = mk(), mk(), mk(), mk()
	n.mW, n.vW, n.mB, n.vB = mk(), mk(), mk(), mk()
	n.acts = make([][]float64, L+1)
	n.deltas = make([][]float64, L+1)
	for l := 0; l < L; l++ {
		in, out := sizes[l], sizes[l+1]
		n.W[l] = make([]float64, in*out)
		std := math.Sqrt(2 / float64(in))
		for i := range n.W[l] {
			n.W[l][i] = rng.NormFloat64() * std
		}
		n.B[l] = make([]float64, out)
		n.gW[l], n.gB[l] = make([]float64, in*out), make([]float64, out)
		n.mW[l], n.vW[l] = make([]float64, in*out), make([]float64, in*out)
		n.mB[l], n.vB[l] = make([]float64, out), make([]float64, out)
	}
	for l := 0; l <= L; l++ {
		n.acts[l] = make([]float64, sizes[l])
		n.deltas[l] = make([]float64, sizes[l])
	}
	return n
}

// Forward runs the network. The result belongs to the network:
// copy it if you need it after the next call.
func (n *Net) Forward(x []float64) []float64 {
	copy(n.acts[0], x)
	L := len(n.W)
	for l := 0; l < L; l++ {
		in, out := n.Sizes[l], n.Sizes[l+1]
		a, z, W := n.acts[l], n.acts[l+1], n.W[l]
		copy(z, n.B[l])
		for i := 0; i < in; i++ {
			xi := a[i]
			if xi == 0 {
				continue // skip zeros, this is fast for one-hot inputs
			}
			for j := 0; j < out; j++ {
				z[j] += W[j*in+i] * xi
			}
		}
		if l < L-1 {
			for j := range z {
				if z[j] < 0 {
					z[j] = 0
				}
			}
		}
	}
	return n.acts[L]
}

// Backward adds the gradients for the last Forward call.
// gradOut is d(loss)/d(output).
func (n *Net) Backward(gradOut []float64) {
	L := len(n.W)
	copy(n.deltas[L], gradOut)
	for l := L - 1; l >= 0; l-- {
		in, out := n.Sizes[l], n.Sizes[l+1]
		a, d, W := n.acts[l], n.deltas[l+1], n.W[l]
		gW, gB := n.gW[l], n.gB[l]
		for j := 0; j < out; j++ {
			gB[j] += d[j]
		}
		for i := 0; i < in; i++ {
			if a[i] == 0 {
				continue
			}
			for j := 0; j < out; j++ {
				gW[j*in+i] += d[j] * a[i]
			}
		}
		if l > 0 {
			prev := n.deltas[l]
			for i := 0; i < in; i++ {
				if a[i] <= 0 { // ReLU gradient is 0 here
					prev[i] = 0
					continue
				}
				s := 0.0
				for j := 0; j < out; j++ {
					s += W[j*in+i] * d[j]
				}
				prev[i] = s
			}
		}
	}
}

// Adam changes the weights with the Adam method and clears the gradients.
// The gradients are divided by batch. clip limits the size of the gradient.
func (n *Net) Adam(lr float64, batch int, clip float64) {
	const b1, b2, epsA = 0.9, 0.999, 1e-8
	n.t++
	scale := 1 / float64(batch)
	// Clip the total size of the gradient.
	norm := 0.0
	for l := range n.W {
		for _, g := range n.gW[l] {
			norm += g * g
		}
		for _, g := range n.gB[l] {
			norm += g * g
		}
	}
	norm = math.Sqrt(norm) * scale
	if clip > 0 && norm > clip {
		scale *= clip / norm
	}
	c1 := 1 - math.Pow(b1, float64(n.t))
	c2 := 1 - math.Pow(b2, float64(n.t))
	upd := func(w, g, m, v []float64) {
		for i := range w {
			gi := g[i] * scale
			m[i] = b1*m[i] + (1-b1)*gi
			v[i] = b2*v[i] + (1-b2)*gi*gi
			w[i] -= lr * (m[i] / c1) / (math.Sqrt(v[i]/c2) + epsA)
			g[i] = 0
		}
	}
	for l := range n.W {
		upd(n.W[l], n.gW[l], n.mW[l], n.vW[l])
		upd(n.B[l], n.gB[l], n.mB[l], n.vB[l])
	}
}

// CopyFrom copies the weights of another network of the same shape.
func (n *Net) CopyFrom(o *Net) {
	for l := range n.W {
		copy(n.W[l], o.W[l])
		copy(n.B[l], o.B[l])
	}
}

// ZeroGrad clears the gradients.
func (n *Net) ZeroGrad() {
	for l := range n.W {
		clear(n.gW[l])
		clear(n.gB[l])
	}
}

// GradW gives one stored weight gradient. Tests use it.
func GradW(n *Net, layer, i int) float64 { return n.gW[layer][i] }
