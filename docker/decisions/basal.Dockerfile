FROM ghcr.io/rkinas/basal-serve:3.0.3@sha256:70cb466f3f470a3b608ebd085fab03c73c1f146f6f75cc06a33c85f8749c6b1d

# Keep the upstream serving defaults and reject oversized inputs during evaluation.
ENTRYPOINT ["basal-serve", "--host", "0.0.0.0", "--port", "8000", "--prepared", "auto", "--stall-exit", "on", "--context-overflow", "refuse"]
CMD ["--model", "Remek/basal-2.0-mini", "--mode", "eager", "--device", "cuda"]
