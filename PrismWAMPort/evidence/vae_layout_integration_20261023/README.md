# Approved frozen depth VAE channels-last runtime integration

The user selected the faster VAE path after reviewing the bounded loss/gradient differences and22.4% throughput gain in `../vae_optional_quality_20261022/`. This helper implements that selection without changing architecture, weights, dtype, causal padding, temporal caches, or target masks.

Runtime API agreed with the elastic training owner:

```python
runtime = S1Runtime(root, prefix_export, device,
                    optimize_vae_channels_last=config.vae_channels_last)
report['vae_layout'] = runtime.vae_layout_receipt
```

The elastic worker owns `S1Config.vae_channels_last`, approved new-run config value `true`, and checkpoint provenance. The runtime keyword defaults to `False` for compatibility with existing diagnostic callers; the selected production configuration must explicitly pass `True`. No training is launched merely by publishing the helper. `runtime.vae_layout_receipt` records enabled state, policy version, Conv3d count, gradient-fallback policy, and helper source SHA256. Existing strict config/source checks must prevent silent mode-switch resume.

Only the existing depth VAE's Conv3d `_conv_forward` dispatch is wrapped, after its causal-padding code. Inputs and convolution weights use channels_last_3d for frozen calls. If input, weight or bias requires gradients, original dispatch executes. Layout copies are lazy, unregistered, omitted from state dict/checkpoints, and invalidated on weight identity/version/device/dtype/shape/stride change. Disabling via `install_vae_channels_last(runtime.model.vae, False)` releases those copies and restores reference execution; callers must also update their explicit run/provenance mode rather than changing a live run silently.

Seven CPU tests passed: disabled exact reference/no cached state; enabled layout and tensor/state identity; exact input-gradient fallback; trainable weight/bias fallback; disable/reenable; refresh after weight mutation; explicit Boolean type. Syntax/diff checks passed. Prior real-model optional assessment tested the same layout/gradient-guard mechanism. The elastic owner will run the integrated enabled-config model checkpoint/replay probe after its currently running baseline three-rank probe; no competing GPU test was launched here. This commit does not claim that pending integration probe has passed.
