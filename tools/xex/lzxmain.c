#include <stdio.h>
#include <stdlib.h>
size_t lzx_dec(unsigned char* in, size_t inlen, unsigned char* out, size_t outlen, int wbits, int frame, int reset);
int main(int c, char** v) {
  FILE* f = fopen(v[1], "rb"); fseek(f, 0, 2); long n = ftell(f); fseek(f, 0, 0);
  unsigned char* in = malloc(n); fread(in, 1, n, f); fclose(f);
  size_t outlen = strtoul(v[3], 0, 0); int wbits = atoi(v[4]);
  unsigned char* out = calloc(1, outlen);
  size_t got = lzx_dec(in, n, out, outlen, wbits, 0x8000, 0);
  FILE* o = fopen(v[2], "wb"); fwrite(out, 1, outlen, o); fclose(o);
  printf("got %zu of %zu\n", got, outlen); return 0;
}
