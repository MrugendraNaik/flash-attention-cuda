# Set ARCH for your GPU:
#   sm_75 Turing (T4, RTX 20xx)   sm_80 A100   sm_86 RTX 30xx
#   sm_89 RTX 40xx / L4           sm_90 H100
ARCH  ?= sm_80
NVCC  ?= nvcc
FLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xptxas -v

flash_attn: src/flash_attn.cu
	$(NVCC) $(FLAGS) $< -o $@

bench: flash_attn
	./flash_attn
	./flash_attn --causal --csv results_causal.csv

profile: flash_attn
	bash scripts/profile.sh

clean:
	rm -rf flash_attn results*.csv profiles

.PHONY: bench profile clean
