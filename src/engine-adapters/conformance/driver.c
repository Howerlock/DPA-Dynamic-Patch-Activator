/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
/* Reference host shim for DPA4IN01. All multibyte fields on the wire are
 * little endian. This implementation targets little-endian CPU hosts. */
#include <dpa_qwen4.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

enum { BAD_BANK=10, BAD_TOKEN=11, BAD_SHAPE=12, INTERNAL=70 };
static int read_exact(void *buf, size_t n) { return fread(buf,1,n,stdin)==n; }
static int put(FILE *out, const void *bytes, size_t n) { return fwrite(bytes,1,n,out)==n; }

/* Per record, invoke the host's real PLE hook here. The harness supplies
 * synthetic post-dequantization values in place of large embedding tables. */
static int step(FILE *out, dpa_q4_sequence *s, const dpa_v1_handle *h,
                dpa_q4_format fmt) {
    uint32_t header[4], ids[64], hits;
    unsigned char *plane;
    size_t n, bytes;
    dpa_q4_result rc;
    dpa_q4_view view;
    if (!read_exact(header,sizeof header)) return INTERNAL;
    n=header[0];
    if (n==0 || n>64 || header[1]>n) return INTERNAL;
    bytes=n*2048u*(fmt==DPA_Q4_F32 ? 4u : 2u);
    plane=(unsigned char *)malloc(bytes);
    if (!plane) return INTERNAL;
    if (!read_exact(ids,n*sizeof ids[0]) || !read_exact(plane,bytes)) {
        free(plane);
        return INTERNAL;
    }
    view.data=plane;
    view.bytes=bytes;
    view.tokens=n;
    view.heads=header[2];
    view.width=header[3];
    view.format=fmt;
    rc=dpa_q4_prepare(s,h,ids,n,view);
    if (rc!=DPA_Q4_OK) {
        free(plane);
        if (rc==DPA_Q4_SHAPE) return BAD_SHAPE;
        if (rc==DPA_Q4_STAGE) return BAD_TOKEN;
        return INTERNAL;
    }
    hits=(uint32_t)s->head_hits;
    if (!put(out,&hits,sizeof hits) || !put(out,plane,bytes)) {
        free(plane);
        return INTERNAL;
    }
    free(plane);
    return dpa_q4_commit(s,h,header[1])==DPA_Q4_OK ? 0 : INTERNAL;
}

int main(void) {
    char magic[8], keys[3][65]={{0}}, names[20][33]={{0}}, sums[20][65]={{0}};
    uint32_t fields[5], i, abi=dpa_v1_abi();
    uint64_t fp;
    dpa_v1_bank banks[20];
    dpa_v1_handle *h;
    dpa_q4_format fmt;
    dpa_q4_sequence s=DPA_Q4_INIT;
    int rc=INTERNAL;
    FILE *out;
    unsigned char buf[8192];
    size_t n;
    if (abi!=1 || *(const unsigned char *)&abi!=1 ||
        !read_exact(magic,8) || memcmp(magic,"DPA4IN01",8)) return INTERNAL;
    for (i=0;i<3;++i) if (!read_exact(keys[i],64)) return INTERNAL;
    if (!read_exact(&fp,8) || !read_exact(fields,sizeof fields)) return INTERNAL;
    if (fields[3]>20 || !fields[4] || fields[4]>32) return INTERNAL;
    fmt=(dpa_q4_format)fields[2];
    for (i=0;i<fields[3];++i) {
        if (!read_exact(names[i],32) || !read_exact(sums[i],64)) return INTERNAL;
        banks[i].name=names[i];
        banks[i].sha256=sums[i];
    }
    {
        dpa_v1_qwen4 id={keys[0],keys[1],keys[2],fp,fields[0],fields[1]};
        h=dpa_v1_open(".",&id,banks,fields[3],64u<<20);
    }
    if (!h) return BAD_BANK;
    out=tmpfile();
    if (!out || dpa_q4_init(&s,h,fields[1],fmt)!=DPA_Q4_OK) goto done;
    if (!put(out,"DPA4OK01",8) || !put(out,&abi,4) || !put(out,s.domain,64)) goto done;
    for (i=0;i<fields[4];++i) {
        int error=step(out,&s,h,fmt);
        if (error) { rc=error; goto done; }
    }
    if (fgetc(stdin)!=EOF || ferror(stdin) || fseek(out,0,SEEK_SET)) goto done;
    while ((n=fread(buf,1,sizeof buf,out))!=0)
        if (!put(stdout,buf,n)) goto done;
    if (!ferror(out) && fflush(stdout)==0) rc=0;
done:
    if (out) fclose(out);
    dpa_q4_release(&s);
    dpa_v1_close(h);
    return rc;
}
