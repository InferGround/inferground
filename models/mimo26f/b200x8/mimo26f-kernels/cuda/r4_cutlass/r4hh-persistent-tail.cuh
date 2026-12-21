// Host lifecycle adapter for the qualified SGLang grouped GEMM templates.
// The original eager API stays available as a same-math comparison oracle.
#include <array>
#include <new>
#include <type_traits>

namespace mimo26f_r4 {
template<class T> struct PinnedTable {
  T* host=nullptr;
  T* device=nullptr;
  size_t bytes=0;
  explicit PinnedTable(size_t capacity):bytes(capacity*sizeof(T)) {
    static_assert(std::is_trivially_copyable<T>::value,"CUDA metadata must be byte-copyable");
    cuda_ok(cudaMallocHost(reinterpret_cast<void**>(&host),bytes));
    for(size_t i=0;i<capacity;++i)::new (static_cast<void*>(host+i)) T{};
    auto status=cudaMalloc(reinterpret_cast<void**>(&device),bytes);
    if(status!=cudaSuccess) {
      if(cudaFreeHost(host)!=cudaSuccess)std::abort();
      host=nullptr;cuda_ok(status);
    }
  }
  void upload(size_t count,cudaStream_t stream) {
    if(count*sizeof(T)>bytes)throw std::invalid_argument("metadata extent exceeds capacity");
    cuda_ok(cudaMemcpyAsync(device,host,count*sizeof(T),cudaMemcpyHostToDevice,stream));
  }
  ~PinnedTable() {
    // The owning context drains its bound stream before these destructors.
    if(device && cudaFree(device)!=cudaSuccess)std::abort();
    if(host && cudaFreeHost(host)!=cudaSuccess)std::abort();
  }
  PinnedTable(const PinnedTable&)=delete;
  PinnedTable& operator=(const PinnedTable&)=delete;
};

struct PersistentMeta {
  virtual void prepare(int,const int*,const void* const*,const void* const*,
      const float* const*,const float* const*,void* const*)=0;
  virtual void enqueue(cudaStream_t)=0;
  virtual size_t device_bytes() const=0;
  virtual size_t pinned_bytes() const=0;
  virtual ~PersistentMeta()=default;
};

template<bool Swap> struct FixedMetadata final:PersistentMeta {
  using Schedule=GroupSchedule<Swap>;
  using Layout=std::conditional_t<Swap,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>;
  using Traits=GroupTraits<cutlass::bfloat16_t,Schedule,Layout>;
  using Kernel=typename Traits::GemmKernel;
  using Gemm=typename Traits::Gemm;
  using PS=typename Traits::UnderlyingProblemShape;
  using StrideA=typename Traits::StrideA;
  using StrideB=typename Traits::StrideB;
  using StrideC=typename Traits::StrideC;
  using LSA=typename Schedule::LayoutSFA;
  using LSB=typename Schedule::LayoutSFB;
  using SC=typename Schedule::ScaleConfig;
  using F8=cutlass::float_e4m3_t;
  using BF16=cutlass::bfloat16_t;
  int capacity,n,k,count=0;
  PinnedTable<PS> problems;
  PinnedTable<const F8*> ap,bp;
  PinnedTable<const float*> asp,bsp;
  PinnedTable<BF16*> dp;
  PinnedTable<StrideA> astrides;
  PinnedTable<StrideB> bstrides;
  PinnedTable<StrideC> cstrides;
  PinnedTable<LSA> las;
  PinnedTable<LSB> lbs;
  typename Kernel::Arguments args{};
  void* workspace=nullptr;
  size_t workspace_bytes=0;
  FixedMetadata(int cap,int columns,int reduction,int device,int sms):
      capacity(cap),n(columns),k(reduction),problems(cap),ap(cap),bp(cap),
      asp(cap),bsp(cap),dp(cap),astrides(cap),bstrides(cap),cstrides(cap),las(cap),lbs(cap) {
    typename Kernel::MainloopArguments mainloop{ap.device,astrides.device,bp.device,bstrides.device,
      asp.device,las.device,bsp.device,lbs.device};
    typename Kernel::EpilogueArguments epilogue{{},nullptr,cstrides.device,dp.device,cstrides.device};
    cutlass::KernelHardwareInfo hw{};hw.device_id=device;hw.sm_count=sms;
    args={cutlass::gemm::GemmUniversalMode::kGrouped,{capacity,problems.device,nullptr},mainloop,epilogue,hw};
    workspace_bytes=Gemm::get_workspace_size(args);
    if(workspace_bytes>64*1024*1024 || pinned_bytes()>64*1024*1024-workspace_bytes)
      throw std::invalid_argument("persistent metadata exceeds the external probe cap");
    if(workspace_bytes)cuda_ok(cudaMalloc(&workspace,workspace_bytes));
  }
  ~FixedMetadata() override {
    if(workspace && cudaFree(workspace)!=cudaSuccess)std::abort();
  }
  size_t pinned_bytes() const override {
    return problems.bytes+ap.bytes+bp.bytes+asp.bytes+bsp.bytes+dp.bytes+
      astrides.bytes+bstrides.bytes+cstrides.bytes+las.bytes+lbs.bytes;
  }
  size_t device_bytes() const override {return pinned_bytes()+workspace_bytes;}
  void prepare(int groups,const int* rows,const void* const* a,const void* const* b,
      const float* const* sa,const float* const* sb,void* const* output) override {
    count=0;
    for(int g=0;g<groups;++g) {
      int m=rows[g];if(!m)continue;
      int pm=Swap?n:m;int pn=Swap?m:n;
      problems.host[count]=make_shape(pm,pn,k);
      const auto* aa=static_cast<const F8*>(a[g]);
      const auto* bb=static_cast<const F8*>(b[g]);
      ap.host[count]=Swap?bb:aa;bp.host[count]=Swap?aa:bb;
      asp.host[count]=Swap?sb[g]:sa[g];bsp.host[count]=Swap?sa[g]:sb[g];
      dp.host[count]=static_cast<BF16*>(output[g]);
      astrides.host[count]=cutlass::make_cute_packed_stride(StrideA{},make_shape(pm,k,1));
      bstrides.host[count]=cutlass::make_cute_packed_stride(StrideB{},make_shape(pn,k,1));
      cstrides.host[count]=cutlass::make_cute_packed_stride(StrideC{},make_shape(pm,pn,1));
      las.host[count]=SC::tile_atom_to_shape_SFA(make_shape(pm,pn,k,1));
      lbs.host[count]=SC::tile_atom_to_shape_SFB(make_shape(pm,pn,k,1));
      ++count;
    }
    args.problem_shape={count,problems.device,nullptr};
    if(count) {
      cutlass_ok(Gemm::can_implement(args));
      if(Gemm::get_workspace_size(args)>workspace_bytes)
        throw std::invalid_argument("prepared workspace exceeds fixed construction capacity");
    }
  }
  void enqueue(cudaStream_t stream) override {
    if(!count)return;
    problems.upload(count,stream);ap.upload(count,stream);bp.upload(count,stream);
    asp.upload(count,stream);bsp.upload(count,stream);dp.upload(count,stream);
    astrides.upload(count,stream);bstrides.upload(count,stream);cstrides.upload(count,stream);
    las.upload(count,stream);lbs.upload(count,stream);
    Gemm gemm;cutlass_ok(gemm.initialize(args,workspace,stream));cutlass_ok(gemm.run(stream));
  }
};

enum class PersistentState {Idle,Prepared,Busy,Poisoned};
struct PersistentContext {
  int device=-1,capacity,n,k;
  cudaStream_t stream;
  PersistentState state=PersistentState::Idle;
  std::unique_ptr<PersistentMeta> swapped,plain;
  PersistentMeta* selected=nullptr;
  PersistentContext(int cap,int columns,int reduction,cudaStream_t caller):
      capacity(cap),n(columns),k(reduction),stream(caller) {
    cuda_ok(cudaGetDevice(&device));int sms=0;
    cuda_ok(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    int stream_device=-1;cuda_ok(cudaStreamGetDevice(stream,&stream_device));
    if(stream_device!=device)throw std::invalid_argument("caller stream device mismatch");
    unsigned flags=0;cuda_ok(cudaStreamGetFlags(stream,&flags));
    if(!(flags&cudaStreamNonBlocking))throw std::invalid_argument("caller stream must be nonblocking");
    swapped=std::make_unique<FixedMetadata<true>>(capacity,n,k,device,sms);
    plain=std::make_unique<FixedMetadata<false>>(capacity,n,k,device,sms);
    if(device_bytes()>64*1024*1024)throw std::invalid_argument("combined metadata cap exceeded");
  }
  void owner() const {
    int current=-1;cuda_ok(cudaGetDevice(&current));
    if(current!=device)throw std::invalid_argument("persistent context device mismatch");
  }
  size_t device_bytes() const {return swapped->device_bytes()+plain->device_bytes();}
  size_t pinned_bytes() const {return swapped->pinned_bytes()+plain->pinned_bytes();}
  void finish() {
    owner();
    if(state==PersistentState::Busy || state==PersistentState::Poisoned) {
      auto status=cudaStreamSynchronize(stream);
      if(status!=cudaSuccess){state=PersistentState::Poisoned;cuda_ok(status);}
    }
    if(state!=PersistentState::Poisoned)state=PersistentState::Idle;
  }
  ~PersistentContext() {
    // A failed drain cannot authorize releasing borrowed tensor metadata.
    try {owner();finish();} catch(...) {
      std::fputs("persistent grouped context: drain failed; retaining live storage by abort\n",stderr);
      std::abort();
    }
  }
};
inline PersistentContext* persistent_context(void* opaque) {
  if(!opaque)throw std::invalid_argument("null persistent context");
  return static_cast<PersistentContext*>(opaque);
}
} // namespace mimo26f_r4

extern "C" int mimo26f_r4_persistent_create(int groups,int n,int k,void* stream,void** opaque) {
  using namespace mimo26f_r4;
  try {
    if(!opaque)throw std::invalid_argument("missing persistent context output");*opaque=nullptr;
    if(groups<1 || groups>64 || n<128 || n>131072 || n%128 || k<128 || k>32768 || k%128 || !stream)
      throw std::invalid_argument("invalid persistent geometry or default stream");
    auto pending=std::make_unique<PersistentContext>(groups,n,k,static_cast<cudaStream_t>(stream));
    *opaque=pending.release();last_error.clear();return 0;
  } catch(const std::exception& error){last_error=error.what();return 1;}
}
extern "C" int mimo26f_r4_persistent_prepare(void* opaque,int groups,const int* rows,
    const void* const* a,const void* const* b,const float* const* sa,
    const float* const* sb,void* const* output) {
  using namespace mimo26f_r4;
  try {
    auto* context=persistent_context(opaque);
    if(context->state!=PersistentState::Idle)throw std::invalid_argument("persistent context is not idle");
    if(groups<1 || groups>context->capacity || !rows)throw std::invalid_argument("invalid persistent group table");
    int total=0;
    for(int g=0;g<groups;++g) {
      if(rows[g]<0 || rows[g]>512)throw std::invalid_argument("persistent row capacity exceeded");
      total+=rows[g];
    }
    if(total>8192)throw std::invalid_argument("persistent logical row capacity exceeded");
    if(total && (!a || !b || !sa || !sb || !output))throw std::invalid_argument("missing persistent pointer table");
    std::vector<PtrRange> reads,writes;
    for(int g=0;g<groups;++g) {
      if(!rows[g])continue;
      reads.emplace_back(a[g],size_t(rows[g])*context->k);
      reads.emplace_back(b[g],size_t(context->n)*context->k);
      reads.emplace_back(sa[g],size_t(rows[g])*(context->k/128)*4);
      reads.emplace_back(sb[g],size_t(context->n/128)*(context->k/128)*4);
      writes.emplace_back(output[g],size_t(rows[g])*context->n*2);
    }
    for(size_t i=0;i<writes.size();++i) {
      for(size_t j=0;j<i;++j)if(writes[i].overlaps(writes[j]))throw std::invalid_argument("persistent outputs overlap");
      for(const auto& read:reads)if(writes[i].overlaps(read))throw std::invalid_argument("persistent output aliases a read tensor");
    }
    context->owner();
    for(const auto& range:reads)range.check_device(context->device);
    for(const auto& range:writes)range.check_device(context->device);
    context->selected=(total<=2048 && context->k>=2048)?context->swapped.get():context->plain.get();
    context->selected->prepare(groups,rows,a,b,sa,sb,output);
    context->state=PersistentState::Prepared;last_error.clear();return 0;
  } catch(const std::exception& error){last_error=error.what();return 1;}
}
extern "C" int mimo26f_r4_persistent_enqueue(void* opaque) {
  using namespace mimo26f_r4;PersistentContext* context=nullptr;bool accepted=false;
  try {
    context=persistent_context(opaque);context->owner();
    if(context->state!=PersistentState::Prepared)throw std::invalid_argument("persistent enqueue requires a prepared context");
    context->state=PersistentState::Busy;accepted=true;context->selected->enqueue(context->stream);
    last_error.clear();return 0;
  } catch(const std::exception& error) {
    if(accepted)context->state=PersistentState::Poisoned;
    last_error=error.what();return 1;
  }
}
extern "C" int mimo26f_r4_persistent_finish(void* opaque) {
  using namespace mimo26f_r4;
  try {persistent_context(opaque)->finish();last_error.clear();return 0;}
  catch(const std::exception& error){last_error=error.what();return 1;}
}
extern "C" int mimo26f_r4_persistent_destroy(void* opaque) {
  using namespace mimo26f_r4;
  try {auto* context=persistent_context(opaque);context->owner();delete context;last_error.clear();return 0;}
  catch(const std::exception& error){last_error=error.what();return 1;}
}
extern "C" size_t mimo26f_r4_persistent_device_bytes(void* opaque) {
  return opaque?static_cast<mimo26f_r4::PersistentContext*>(opaque)->device_bytes():0;
}
extern "C" size_t mimo26f_r4_persistent_pinned_bytes(void* opaque) {
  return opaque?static_cast<mimo26f_r4::PersistentContext*>(opaque)->pinned_bytes():0;
}
