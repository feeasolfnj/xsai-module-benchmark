#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* Portable test vector byte layout is little endian. The supported target
 * architectures are little endian; do not silently reinterpret other hosts. */
static inline int module_reference_active(void){return getenv("BENCH_MODULE_REFERENCE_MODE")!=NULL;}
static inline void reference_fail(const char *what){fprintf(stderr,"REFERENCE IO: %s\n",what);exit(2);}
static inline FILE *reference_in(void){
 const uint16_t one=1;if(*(const unsigned char*)&one!=1)reference_fail("Requires little-endian host");
 FILE*f=fopen("reference-input.bin","rb");if(!f)reference_fail("Missing reference-input.bin");return f;
}
static inline void reference_read(FILE*f,void*p,size_t n){if(fread(p,1,n,f)!=n)reference_fail("Truncated reference input");}
static inline void reference_in_close(FILE*f){if(fgetc(f)!=EOF||ferror(f))reference_fail("Invalid reference input length");if(fclose(f))reference_fail("Input close failed");}
static inline FILE *reference_out(void){FILE*f=fopen("reference-output.bin","wb");if(!f)reference_fail("Cannot open reference output");return f;}
static inline void reference_write(FILE*f,const void*p,size_t n){if(fwrite(p,1,n,f)!=n)reference_fail("Reference output write failed");}
static inline void reference_out_close(FILE*f){if(fclose(f))reference_fail("Output close failed");}
static inline void reference_single_bank(int bank){if(bank!=1)reference_fail("Reference mode requires exactly one input");}
