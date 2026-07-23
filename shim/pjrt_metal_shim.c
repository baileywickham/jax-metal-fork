// PJRT shim for Apple's jax-metal plugin (pjrt_plugin_metal_14.dylib).
//
// The 2024-era Metal plugin predates PJRT memory spaces: its devices expose
// no addressable memories and its buffers report no memory kind, while its
// executables report output memory kind "device". Modern jaxlib's IFRT layer
// CHECK-crashes on that inconsistency (buffer kind "(default)" vs sharding
// kind "device") when creating output arrays.
//
// Fix: synthesize one fake "device" memory space per device and answer all
// PJRT_Memory_* queries ourselves, so buffers, devices, and executables agree
// on kind "device". Any fake memory pointer that would flow back into the
// real plugin (BufferFromHostBuffer, CopyToMemory, ...) is translated to the
// corresponding device pointer first — the real plugin never sees a fake
// handle.

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pjrt_c_api.h"

#define SHIM_MAGIC 0x4a4d5348u  // "JMSH"
#define MAX_DEVICES 16

static const char kKindDevice[] = "device";

typedef struct {
  uint32_t magic;
  int id;
  PJRT_Device* device;
  PJRT_Memory* self_list[1];   // stable storage for Device_AddressableMemories
  PJRT_Device* device_list[1]; // stable storage for Memory_AddressableByDevices
} FakeMemory;

static const PJRT_Api* real_api = NULL;
static PJRT_Api shim_api;
static int debug = 0;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static FakeMemory g_mems[MAX_DEVICES];
static int g_num_mems = 0;
static PJRT_Memory* g_client_mem_list[MAX_DEVICES];  // for Client_AddressableMemories

static FakeMemory* FakeForDevice(PJRT_Device* device) {
  pthread_mutex_lock(&g_mu);
  for (int i = 0; i < g_num_mems; ++i) {
    if (g_mems[i].device == device) {
      pthread_mutex_unlock(&g_mu);
      return &g_mems[i];
    }
  }
  if (g_num_mems >= MAX_DEVICES) {
    pthread_mutex_unlock(&g_mu);
    return NULL;
  }
  FakeMemory* m = &g_mems[g_num_mems];
  m->magic = SHIM_MAGIC;
  m->id = g_num_mems;
  m->device = device;
  m->self_list[0] = (PJRT_Memory*)m;
  m->device_list[0] = device;
  g_client_mem_list[g_num_mems] = (PJRT_Memory*)m;
  g_num_mems++;
  pthread_mutex_unlock(&g_mu);
  if (debug) fprintf(stderr, "SHIM: created fake memory %d for device %p\n",
                     m->id, (void*)device);
  return m;
}

static int IsFakeMemory(const void* p) {
  return p != NULL && ((const FakeMemory*)p)->magic == SHIM_MAGIC &&
         (const FakeMemory*)p >= g_mems && (const FakeMemory*)p < g_mems + MAX_DEVICES;
}

// ---- PJRT_Memory_* accessors for fake memories ----
static PJRT_Error* Shim_Memory_Id(PJRT_Memory_Id_Args* args) {
  args->id = ((FakeMemory*)args->memory)->id;
  return NULL;
}
static PJRT_Error* Shim_Memory_Kind(PJRT_Memory_Kind_Args* args) {
  args->kind = kKindDevice;
  args->kind_size = sizeof(kKindDevice) - 1;
  return NULL;
}
static PJRT_Error* Shim_Memory_Kind_Id(PJRT_Memory_Kind_Id_Args* args) {
  args->kind_id = 1;
  return NULL;
}
static PJRT_Error* Shim_Memory_DebugString(PJRT_Memory_DebugString_Args* args) {
  args->debug_string = "device memory (jax-metal shim)";
  args->debug_string_size = strlen(args->debug_string);
  return NULL;
}
static PJRT_Error* Shim_Memory_ToString(PJRT_Memory_ToString_Args* args) {
  args->to_string = "device";
  args->to_string_size = strlen(args->to_string);
  return NULL;
}
static PJRT_Error* Shim_Memory_AddressableByDevices(
    PJRT_Memory_AddressableByDevices_Args* args) {
  FakeMemory* m = (FakeMemory*)args->memory;
  args->devices = m->device_list;
  args->num_devices = 1;
  return NULL;
}

// ---- device/client/buffer-side memory queries ----
static PJRT_Error* Shim_Device_DefaultMemory(
    PJRT_Device_DefaultMemory_Args* args) {
  args->memory = (PJRT_Memory*)FakeForDevice(args->device);
  return NULL;
}
static PJRT_Error* Shim_Device_AddressableMemories(
    PJRT_Device_AddressableMemories_Args* args) {
  FakeMemory* m = FakeForDevice(args->device);
  args->memories = m->self_list;
  args->num_memories = 1;
  return NULL;
}
static PJRT_Error* Shim_Client_AddressableMemories(
    PJRT_Client_AddressableMemories_Args* args) {
  // Enumerate devices through the real plugin, materialize a fake per device.
  PJRT_Client_AddressableDevices_Args dargs;
  memset(&dargs, 0, sizeof(dargs));
  dargs.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
  dargs.client = args->client;
  PJRT_Error* err = real_api->PJRT_Client_AddressableDevices(&dargs);
  if (err != NULL) return err;
  for (size_t i = 0; i < dargs.num_addressable_devices; ++i) {
    FakeForDevice(dargs.addressable_devices[i]);
  }
  args->addressable_memories = g_client_mem_list;
  args->num_addressable_memories = g_num_mems;
  return NULL;
}
static PJRT_Error* Shim_Buffer_Memory(PJRT_Buffer_Memory_Args* args) {
  PJRT_Buffer_Device_Args dargs;
  memset(&dargs, 0, sizeof(dargs));
  dargs.struct_size = PJRT_Buffer_Device_Args_STRUCT_SIZE;
  dargs.buffer = args->buffer;
  PJRT_Error* err = real_api->PJRT_Buffer_Device(&dargs);
  if (err != NULL) return err;
  args->memory = (PJRT_Memory*)FakeForDevice(dargs.device);
  return NULL;
}

// ---- translate fake memory handles before they reach the real plugin ----
static PJRT_Error* Shim_BufferFromHostBuffer(
    PJRT_Client_BufferFromHostBuffer_Args* args) {
  if (IsFakeMemory(args->memory)) {
    args->device = ((FakeMemory*)args->memory)->device;
    args->memory = NULL;
  }
  return real_api->PJRT_Client_BufferFromHostBuffer(args);
}
static PJRT_Error* Shim_Buffer_CopyToMemory(
    PJRT_Buffer_CopyToMemory_Args* args) {
  if (IsFakeMemory(args->dst_memory)) {
    PJRT_Buffer_CopyToDevice_Args dargs;
    memset(&dargs, 0, sizeof(dargs));
    dargs.struct_size = PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE;
    dargs.buffer = args->buffer;
    dargs.dst_device = ((FakeMemory*)args->dst_memory)->device;
    PJRT_Error* err = real_api->PJRT_Buffer_CopyToDevice(&dargs);
    args->dst_buffer = dargs.dst_buffer;
    return err;
  }
  return real_api->PJRT_Buffer_CopyToMemory(args);
}
static PJRT_Error* Shim_CreateBuffersForAsyncHostToDevice(
    PJRT_Client_CreateBuffersForAsyncHostToDevice_Args* args) {
  if (IsFakeMemory(args->memory)) {
    args->memory = NULL;  // old plugin never used memory-based transfers
  }
  return real_api->PJRT_Client_CreateBuffersForAsyncHostToDevice(args);
}

// ---- advertise the plugin's true StableHLO version ----
// The 2024-era plugin predates the stablehlo_current_version plugin
// attribute, so modern jaxlib serializes programs at its own (too new)
// StableHLO version and the plugin's deserializer rejects them. Appending
// the attribute makes jaxlib downgrade every artifact to 1.7.5 (the
// StableHLO bundled with jaxlib 0.4.34, the plugin's target).
static int64_t kStablehloCurrent[3] = {1, 4, 0};  // overridable via env
static const int64_t kStablehloMinimum[3] = {0, 9, 0};
static PJRT_NamedValue g_attrs[64];
static size_t g_num_attrs = 0;

static PJRT_Error* Shim_Plugin_Attributes(PJRT_Plugin_Attributes_Args* args) {
  PJRT_Error* err = real_api->PJRT_Plugin_Attributes(args);
  if (err != NULL) return err;
  pthread_mutex_lock(&g_mu);
  if (g_num_attrs == 0) {
    const char* v = getenv("JAX_METAL_SHIM_STABLEHLO");
    if (v != NULL) {
      long a = 0, bb = 0, c = 0;
      if (sscanf(v, "%ld.%ld.%ld", &a, &bb, &c) == 3) {
        kStablehloCurrent[0] = a; kStablehloCurrent[1] = bb; kStablehloCurrent[2] = c;
      }
    }
    size_t n = args->num_attributes;
    if (n > 62) n = 62;
    memcpy(g_attrs, args->attributes, n * sizeof(PJRT_NamedValue));
    PJRT_NamedValue* cur = &g_attrs[n];
    memset(cur, 0, sizeof(*cur));
    cur->struct_size = PJRT_NamedValue_STRUCT_SIZE;
    cur->name = "stablehlo_current_version";
    cur->name_size = strlen(cur->name);
    cur->type = PJRT_NamedValue_kInt64List;
    cur->int64_array_value = kStablehloCurrent;
    cur->value_size = 3;
    PJRT_NamedValue* min = &g_attrs[n + 1];
    memset(min, 0, sizeof(*min));
    min->struct_size = PJRT_NamedValue_STRUCT_SIZE;
    min->name = "stablehlo_minimum_version";
    min->name_size = strlen(min->name);
    min->type = PJRT_NamedValue_kInt64List;
    min->int64_array_value = kStablehloMinimum;
    min->value_size = 3;
    g_num_attrs = n + 2;
  }
  pthread_mutex_unlock(&g_mu);
  args->attributes = g_attrs;
  args->num_attributes = g_num_attrs;
  return NULL;
}

// ---- entry point ----
const PJRT_Api* GetPjrtApi(void) {
  if (real_api == NULL) {
    debug = getenv("JAX_METAL_SHIM_DEBUG") != NULL;
    const char* path = getenv("JAX_METAL_SHIM_REAL_PLUGIN");
    if (path == NULL) {
      fprintf(stderr, "pjrt_metal_shim: JAX_METAL_SHIM_REAL_PLUGIN not set\n");
      return NULL;
    }
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == NULL) {
      fprintf(stderr, "pjrt_metal_shim: dlopen(%s) failed: %s\n", path,
              dlerror());
      return NULL;
    }
    const PJRT_Api* (*get_api)(void) =
        (const PJRT_Api* (*)(void))dlsym(handle, "GetPjrtApi");
    if (get_api == NULL) {
      fprintf(stderr, "pjrt_metal_shim: GetPjrtApi not found in %s\n", path);
      return NULL;
    }
    real_api = get_api();
    if (real_api == NULL) return NULL;

    size_t copy_size = real_api->struct_size < sizeof(PJRT_Api)
                           ? real_api->struct_size
                           : sizeof(PJRT_Api);
    memset(&shim_api, 0, sizeof(shim_api));
    memcpy(&shim_api, real_api, copy_size);
    shim_api.struct_size = copy_size;

    shim_api.PJRT_Memory_Id = Shim_Memory_Id;
    shim_api.PJRT_Memory_Kind = Shim_Memory_Kind;
    shim_api.PJRT_Memory_Kind_Id = Shim_Memory_Kind_Id;
    shim_api.PJRT_Memory_DebugString = Shim_Memory_DebugString;
    shim_api.PJRT_Memory_ToString = Shim_Memory_ToString;
    shim_api.PJRT_Memory_AddressableByDevices = Shim_Memory_AddressableByDevices;
    shim_api.PJRT_Device_DefaultMemory = Shim_Device_DefaultMemory;
    shim_api.PJRT_Device_AddressableMemories = Shim_Device_AddressableMemories;
    shim_api.PJRT_Client_AddressableMemories = Shim_Client_AddressableMemories;
    shim_api.PJRT_Buffer_Memory = Shim_Buffer_Memory;
    shim_api.PJRT_Plugin_Attributes = Shim_Plugin_Attributes;
    shim_api.PJRT_Client_BufferFromHostBuffer = Shim_BufferFromHostBuffer;
    shim_api.PJRT_Buffer_CopyToMemory = Shim_Buffer_CopyToMemory;
    if (real_api->PJRT_Client_CreateBuffersForAsyncHostToDevice != NULL) {
      shim_api.PJRT_Client_CreateBuffersForAsyncHostToDevice =
          Shim_CreateBuffersForAsyncHostToDevice;
    }
    if (debug) {
      fprintf(stderr, "SHIM v2: wrapped %s (struct_size=%zu, ours=%zu)\n",
              path, real_api->struct_size, sizeof(PJRT_Api));
    }
  }
  return &shim_api;
}
