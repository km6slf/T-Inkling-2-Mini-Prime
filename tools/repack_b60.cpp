// Exact repack: T3_1 / P5_1 (integer codes x one scale per 128) -> Q4_0 (codes+8, same fp16 scale per 32). No rounding; verified per block.
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
struct q4{ uint16_t d; uint8_t qs[16]; };
int main(int c,char**v){
  if(c<3) return 1;
  ggml_context*ctx=nullptr; gguf_init_params p{true,&ctx};
  gguf_context*in=gguf_init_from_file(v[1],p); if(!in) return 2;
  gguf_context*out=gguf_init_empty(); gguf_set_kv(out,in);
  int64_t n=gguf_get_n_tensors(in); std::vector<ggml_type> st(n);
  for(int64_t i=0;i<n;i++){ auto*t=ggml_get_tensor(ctx,gguf_get_tensor_name(in,i)); st[i]=t->type; gguf_add_tensor(out,t);
    if(t->type==GGML_TYPE_T3_1||t->type==GGML_TYPE_P5_1) gguf_set_tensor_type(out,t->name,GGML_TYPE_Q4_0); }
  gguf_set_val_u32(out,"general.file_type",2);
  FILE*fi=fopen(v[1],"rb"),*fo=fopen(v[2],"wb");
  size_t ms=gguf_get_meta_size(out); std::vector<uint8_t> m(ms); gguf_get_meta_data(out,m.data()); fwrite(m.data(),1,ms,fo);
  size_t al=gguf_get_alignment(out),off0=gguf_get_data_offset(in); std::atomic<long> bad{0}; long conv=0;
  for(int64_t i=0;i<n;i++){
    auto*t=ggml_get_tensor(ctx,gguf_get_tensor_name(in,i)); int64_t ne=ggml_nelements(t);
    size_t sz=gguf_get_tensor_size(in,i); 
    std::vector<uint8_t> a(sz); fseek(fi,off0+gguf_get_tensor_offset(in,i),SEEK_SET); if(fread(a.data(),1,sz,fi)!=sz) return 3;
    size_t want=gguf_get_tensor_offset(out,i); if((size_t)ftell(fo)!=ms+want){ fprintf(stderr,"offset %s\n",t->name); return 4; }
    size_t w=sz;
    if(st[i]==GGML_TYPE_T3_1||st[i]==GGML_TYPE_P5_1){ conv++;
      size_t bs=ggml_type_size(st[i]); int64_t nb=ne/128; size_t doff= st[i]==GGML_TYPE_T3_1?0:38; std::vector<q4> o(nb*4);
      auto tr=ggml_get_type_traits(st[i])->to_float; std::vector<std::thread> th; const int N=4;
      for(int k=0;k<N;k++) th.emplace_back([&,k]{ float y[128]; for(int64_t b=nb*k/N;b<nb*(k+1)/N;b++){ const uint8_t*s=a.data()+b*bs; tr(s,y,128); uint16_t d; memcpy(&d,s+doff,2); float f=ggml_fp16_to_fp32(d);
        for(int g=0;g<4;g++){ q4&q=o[b*4+g]; q.d=d; int z[32]; for(int j=0;j<32;j++){ float x=y[g*32+j]; int r= f!=0? (int)lrintf(x/f):0; if(r<-2||r>2||(float)r*f!=x) bad++; z[j]=r+8; } for(int j=0;j<16;j++) q.qs[j]=z[j]|(z[j+16]<<4); } } });
      for(auto&x:th) x.join();
      w=o.size()*18; fwrite(o.data(),1,w,fo);
    } else fwrite(a.data(),1,sz,fo);
    static const uint8_t zero[256]={0}; size_t pad=(al-w%al)%al; fwrite(zero,1,pad,fo);
  }
  fclose(fo); printf("converted %ld tensors, inexact weights %ld\n",conv,(long)bad); return bad?5:0; }
