PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
CC ?= cc
KERNEL_FLAGS = -O3 -std=c11 -Wall -Wextra -ffp-contract=off -fPIC -shared
CHOCOLATE = src/march/chocolate
NATIVE = $(CHOCOLATE)/native

.PHONY: all test clean
all: $(CHOCOLATE)/_kernels/recall_kernel.so

$(CHOCOLATE)/_kernels/recall_kernel.so: $(NATIVE)/recall.c $(NATIVE)/residual.h $(NATIVE)/discovery.h $(NATIVE)/series.h $(NATIVE)/ordered_records.h
	mkdir -p $(dir $@)
	$(CC) $(KERNEL_FLAGS) $< -o $@

test: all
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests

clean:
	rm -rf $(CHOCOLATE)/_kernels
