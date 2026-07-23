CC ?= clang
CFLAGS ?= -O2 -Wall -Wextra

pjrt_plugin_metal_shim.dylib: pjrt_metal_shim.c pjrt_c_api.h
	$(CC) $(CFLAGS) -shared -o $@ $<

clean:
	rm -f pjrt_plugin_metal_shim.dylib

.PHONY: clean
