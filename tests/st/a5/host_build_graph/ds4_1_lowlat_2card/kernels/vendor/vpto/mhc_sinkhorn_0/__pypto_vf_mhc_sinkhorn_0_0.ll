; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v64f32.v300(<64 x float>, ptr addrspace(6), <64 x i32>, <256 x i1>) #0

declare void @llvm.hivm.mem.bar.vst.vst()

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

define void @__pypto_vf_mhc_sinkhorn_0_0(ptr addrspace(6) %0, i64 %1, float %2, float %3, float %4) #1 {
  %6 = getelementptr float, ptr addrspace(6) %0, i64 192
  %7 = getelementptr float, ptr addrspace(6) %0, i64 448
  %8 = getelementptr float, ptr addrspace(6) %0, i64 640
  %9 = getelementptr float, ptr addrspace(6) %0, i64 832
  %10 = getelementptr float, ptr addrspace(6) %0, i64 224
  %11 = getelementptr float, ptr addrspace(6) %0, i64 256
  %12 = getelementptr float, ptr addrspace(6) %0, i64 304
  %13 = getelementptr float, ptr addrspace(6) %0, i64 352
  br label %14

14:                                               ; preds = %aivscope.latch, %5
  %15 = phi i64 [ %282, %aivscope.latch ], [ 0, %5 ]
  %16 = icmp slt i64 %15, 1
  br i1 %16, label %17, label %283

17:                                               ; preds = %14
  %18 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %19 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %20 = mul i64 %1, 4
  %21 = trunc i64 %20 to i32
  %22 = icmp sgt i32 %21, 0
  %23 = select i1 %22, i32 %21, i32 0
  %24 = icmp ult i32 %23, 64
  %25 = select i1 %24, i32 %23, i32 64
  %26 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 %25)
  %27 = extractvalue { <256 x i1>, i32 } %26, 0
  %28 = extractvalue { <256 x i1>, i32 } %26, 1
  %29 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %19, i16 2, <256 x i1> %18)
  %30 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %18, i32 1)
  %31 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float %2, <256 x i1> %18, i32 1)
  %32 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float %3, <256 x i1> %18, i32 1)
  %33 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float %4, <256 x i1> %18, i32 1)
  %34 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %18, i32 1)
  %35 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %18, i32 1)
  %36 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %18, i32 1)
  %37 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %19, <64 x i32> %30, <256 x i1> %18)
  %38 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %29, i16 5, <256 x i1> %18)
  %39 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %6, <64 x i32> %29, <256 x i1> %27)
  %40 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %29, i16 4, <256 x i1> %18)
  %41 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %29, i16 3, <256 x i1> %18)
  %42 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %19, <64 x i32> %35, <256 x i1> %18)
  %43 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %19, <64 x i32> %36, <256 x i1> %18)
  %44 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %38, <64 x i32> %37, <256 x i1> %18)
  %45 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %37, <256 x i1> %27)
  %46 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %37, i32 4, <256 x i1> %18)
  %47 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %37, i32 8, <256 x i1> %18)
  %48 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %37, i32 12, <256 x i1> %18)
  %49 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %37, i32 16, <256 x i1> %18)
  %50 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %46, <256 x i1> %27)
  %51 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %47, <256 x i1> %27)
  %52 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %48, <256 x i1> %27)
  %53 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %49, <256 x i1> %27)
  %54 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %41, <64 x i32> %37, <256 x i1> %18)
  %55 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %40, <64 x i32> %37, <256 x i1> %18)
  %56 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %37, i32 20, <256 x i1> %18)
  %57 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %10, <64 x i32> %56, <256 x i1> %27)
  %58 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %44, <256 x i1> %27)
  %59 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %44, <256 x i1> %27)
  %60 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %58, <64 x float> %59, <256 x i1> %27)
  %61 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %44, <256 x i1> %27)
  %62 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %60, <64 x float> %61, <256 x i1> %27)
  %63 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %44, <256 x i1> %27)
  %64 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %62, <64 x float> %63, <256 x i1> %27)
  %65 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %64, <64 x float> %39, <256 x i1> %27)
  %66 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %31, <256 x i1> %27)
  %67 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %66, <64 x float> %45, <256 x i1> %27)
  %68 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %44, i32 4, <256 x i1> %18)
  %69 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %44, i32 8, <256 x i1> %18)
  %70 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %67, float -1.000000e+00, <256 x i1> %27)
  %71 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %70, <256 x i1> %27)
  %72 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %71, float 1.000000e+00, <256 x i1> %27)
  %73 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %34, <64 x float> %72, <256 x i1> %27)
  %74 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %73, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %75 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %44, i32 12, <256 x i1> %18)
  %76 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %44, i32 16, <256 x i1> %18)
  %77 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %44, i32 20, <256 x i1> %18)
  %78 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %68, <256 x i1> %27)
  %79 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %68, <256 x i1> %27)
  %80 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %78, <64 x float> %79, <256 x i1> %27)
  %81 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %68, <256 x i1> %27)
  %82 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %68, <256 x i1> %27)
  %83 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %80, <64 x float> %81, <256 x i1> %27)
  %84 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %83, <64 x float> %82, <256 x i1> %27)
  %85 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %84, <64 x float> %39, <256 x i1> %27)
  %86 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %85, <64 x float> %32, <256 x i1> %27)
  %87 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %86, <64 x float> %50, <256 x i1> %27)
  %88 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %69, <256 x i1> %27)
  %89 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %69, <256 x i1> %27)
  %90 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %88, <64 x float> %89, <256 x i1> %27)
  %91 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %69, <256 x i1> %27)
  %92 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %69, <256 x i1> %27)
  %93 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %75, <256 x i1> %27)
  %94 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %75, <256 x i1> %27)
  %95 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %93, <64 x float> %94, <256 x i1> %27)
  %96 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %75, <256 x i1> %27)
  %97 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %95, <64 x float> %96, <256 x i1> %27)
  %98 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %75, <256 x i1> %27)
  %99 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %90, <64 x float> %91, <256 x i1> %27)
  %100 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %99, <64 x float> %92, <256 x i1> %27)
  %101 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %76, <256 x i1> %27)
  %102 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %76, <256 x i1> %27)
  %103 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %97, <64 x float> %98, <256 x i1> %27)
  %104 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %101, <64 x float> %102, <256 x i1> %27)
  %105 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %100, <64 x float> %39, <256 x i1> %27)
  %106 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %103, <64 x float> %39, <256 x i1> %27)
  %107 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %105, <64 x float> %33, <256 x i1> %27)
  %108 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %106, <64 x float> %33, <256 x i1> %27)
  %109 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %107, <64 x float> %51, <256 x i1> %27)
  %110 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %108, <64 x float> %52, <256 x i1> %27)
  %111 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %76, <256 x i1> %27)
  %112 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %76, <256 x i1> %27)
  %113 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %7, <64 x i32> %77, <256 x i1> %27)
  %114 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %8, <64 x i32> %77, <256 x i1> %27)
  %115 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %9, <64 x i32> %77, <256 x i1> %27)
  %116 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %77, <256 x i1> %27)
  %117 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %113, <64 x float> %114, <256 x i1> %27)
  %118 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %104, <64 x float> %111, <256 x i1> %27)
  %119 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %117, <64 x float> %115, <256 x i1> %27)
  %120 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %118, <64 x float> %112, <256 x i1> %27)
  %121 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %119, <64 x float> %116, <256 x i1> %27)
  %122 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %120, <64 x float> %39, <256 x i1> %27)
  %123 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %55, i32 4, <256 x i1> %18)
  %124 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %121, <64 x float> %39, <256 x i1> %27)
  %125 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %122, <64 x float> %33, <256 x i1> %27)
  %126 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %55, i32 8, <256 x i1> %18)
  %127 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %124, <64 x float> %33, <256 x i1> %27)
  %128 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %125, <64 x float> %53, <256 x i1> %27)
  %129 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %55, i32 12, <256 x i1> %18)
  %130 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %127, <64 x float> %57, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vld.vst()
  %131 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %87, float -1.000000e+00, <256 x i1> %27)
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %74, ptr addrspace(6) %11, <64 x i32> %54, <256 x i1> %27)
  %132 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %131, <256 x i1> %27)
  %133 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %132, float 1.000000e+00, <256 x i1> %27)
  %134 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %34, <64 x float> %133, <256 x i1> %27)
  %135 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %134, float 2.000000e+00, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vst.vst()
  %136 = bitcast <64 x float> %109 to <64 x i32>
  %137 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %136, <64 x i32> %42)
  %138 = bitcast <64 x i32> %137 to <64 x float>
  %139 = bitcast <64 x float> %110 to <64 x i32>
  %140 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %139, <64 x i32> %42)
  %141 = bitcast <64 x i32> %140 to <64 x float>
  %142 = bitcast <64 x float> %128 to <64 x i32>
  %143 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %142, <64 x i32> %42)
  %144 = bitcast <64 x i32> %143 to <64 x float>
  %145 = bitcast <64 x float> %130 to <64 x i32>
  %146 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %145, <64 x i32> %42)
  %147 = bitcast <64 x i32> %146 to <64 x float>
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %135, ptr addrspace(6) %12, <64 x i32> %54, <256 x i1> %27)
  %148 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %109, <64 x float> %138, <256 x i1> %18)
  %149 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %110, <64 x float> %141, <256 x i1> %18)
  %150 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %128, <64 x float> %144, <256 x i1> %18)
  %151 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %130, <64 x float> %147, <256 x i1> %18)
  %152 = bitcast <64 x float> %148 to <64 x i32>
  %153 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %152, <64 x i32> %43)
  %154 = bitcast <64 x i32> %153 to <64 x float>
  %155 = bitcast <64 x float> %149 to <64 x i32>
  %156 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %155, <64 x i32> %43)
  %157 = bitcast <64 x i32> %156 to <64 x float>
  %158 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %148, <64 x float> %154, <256 x i1> %18)
  %159 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %149, <64 x float> %157, <256 x i1> %18)
  %160 = bitcast <64 x float> %150 to <64 x i32>
  %161 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %160, <64 x i32> %43)
  %162 = bitcast <64 x i32> %161 to <64 x float>
  %163 = bitcast <64 x float> %151 to <64 x i32>
  %164 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %163, <64 x i32> %43)
  %165 = bitcast <64 x i32> %164 to <64 x float>
  %166 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %150, <64 x float> %162, <256 x i1> %18)
  %167 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %109, <64 x float> %158, <256 x i1> %27)
  %168 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %110, <64 x float> %159, <256 x i1> %27)
  %169 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %151, <64 x float> %165, <256 x i1> %18)
  %170 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %128, <64 x float> %166, <256 x i1> %27)
  %171 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %167, <256 x i1> %27)
  %172 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %168, <256 x i1> %27)
  %173 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %130, <64 x float> %169, <256 x i1> %27)
  %174 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %170, <256 x i1> %27)
  %175 = bitcast <64 x float> %171 to <64 x i32>
  %176 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %175, <64 x i32> %42)
  %177 = bitcast <64 x i32> %176 to <64 x float>
  %178 = bitcast <64 x float> %172 to <64 x i32>
  %179 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %178, <64 x i32> %42)
  %180 = bitcast <64 x i32> %179 to <64 x float>
  %181 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %173, <256 x i1> %27)
  %182 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %171, <64 x float> %177, <256 x i1> %18)
  %183 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %172, <64 x float> %180, <256 x i1> %18)
  %184 = bitcast <64 x float> %174 to <64 x i32>
  %185 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %184, <64 x i32> %42)
  %186 = bitcast <64 x i32> %185 to <64 x float>
  %187 = bitcast <64 x float> %181 to <64 x i32>
  %188 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %187, <64 x i32> %42)
  %189 = bitcast <64 x i32> %188 to <64 x float>
  %190 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %174, <64 x float> %186, <256 x i1> %18)
  %191 = bitcast <64 x float> %182 to <64 x i32>
  %192 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %191, <64 x i32> %43)
  %193 = bitcast <64 x i32> %192 to <64 x float>
  %194 = bitcast <64 x float> %183 to <64 x i32>
  %195 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %194, <64 x i32> %43)
  %196 = bitcast <64 x i32> %195 to <64 x float>
  %197 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %181, <64 x float> %189, <256 x i1> %18)
  %198 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %182, <64 x float> %193, <256 x i1> %18)
  %199 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %183, <64 x float> %196, <256 x i1> %18)
  %200 = bitcast <64 x float> %190 to <64 x i32>
  %201 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %200, <64 x i32> %43)
  %202 = bitcast <64 x i32> %201 to <64 x float>
  %203 = bitcast <64 x float> %197 to <64 x i32>
  %204 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %203, <64 x i32> %43)
  %205 = bitcast <64 x i32> %204 to <64 x float>
  %206 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %171, <64 x float> %198, <256 x i1> %27)
  %207 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %172, <64 x float> %199, <256 x i1> %27)
  %208 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %190, <64 x float> %202, <256 x i1> %18)
  %209 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %197, <64 x float> %205, <256 x i1> %18)
  %210 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %174, <64 x float> %208, <256 x i1> %27)
  %211 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %206, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %212 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %207, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %213 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %181, <64 x float> %209, <256 x i1> %27)
  %214 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %210, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %215 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %211, <64 x float> %212, <256 x i1> %27)
  %216 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %213, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %217 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %215, <64 x float> %214, <256 x i1> %27)
  %218 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %217, <64 x float> %216, <256 x i1> %27)
  %219 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %218, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %220 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %211, <64 x float> %219, <256 x i1> %27)
  %221 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %212, <64 x float> %219, <256 x i1> %27)
  %222 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %214, <64 x float> %219, <256 x i1> %27)
  %223 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %216, <64 x float> %219, <256 x i1> %27)
  br label %224

224:                                              ; preds = %231, %17
  %225 = phi i16 [ %280, %231 ], [ 0, %17 ]
  %226 = phi <64 x float> [ %276, %231 ], [ %220, %17 ]
  %227 = phi <64 x float> [ %277, %231 ], [ %221, %17 ]
  %228 = phi <64 x float> [ %278, %231 ], [ %222, %17 ]
  %229 = phi <64 x float> [ %279, %231 ], [ %223, %17 ]
  %230 = icmp slt i16 %225, 19
  br i1 %230, label %231, label %281

231:                                              ; preds = %224
  %232 = bitcast <64 x float> %226 to <64 x i32>
  %233 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %232, <64 x i32> %42)
  %234 = bitcast <64 x i32> %233 to <64 x float>
  %235 = bitcast <64 x float> %227 to <64 x i32>
  %236 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %235, <64 x i32> %42)
  %237 = bitcast <64 x i32> %236 to <64 x float>
  %238 = bitcast <64 x float> %228 to <64 x i32>
  %239 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %238, <64 x i32> %42)
  %240 = bitcast <64 x i32> %239 to <64 x float>
  %241 = bitcast <64 x float> %229 to <64 x i32>
  %242 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %241, <64 x i32> %42)
  %243 = bitcast <64 x i32> %242 to <64 x float>
  %244 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %226, <64 x float> %234, <256 x i1> %18)
  %245 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %227, <64 x float> %237, <256 x i1> %18)
  %246 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %228, <64 x float> %240, <256 x i1> %18)
  %247 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %229, <64 x float> %243, <256 x i1> %18)
  %248 = bitcast <64 x float> %244 to <64 x i32>
  %249 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %248, <64 x i32> %43)
  %250 = bitcast <64 x i32> %249 to <64 x float>
  %251 = bitcast <64 x float> %245 to <64 x i32>
  %252 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %251, <64 x i32> %43)
  %253 = bitcast <64 x i32> %252 to <64 x float>
  %254 = bitcast <64 x float> %246 to <64 x i32>
  %255 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %254, <64 x i32> %43)
  %256 = bitcast <64 x i32> %255 to <64 x float>
  %257 = bitcast <64 x float> %247 to <64 x i32>
  %258 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %257, <64 x i32> %43)
  %259 = bitcast <64 x i32> %258 to <64 x float>
  %260 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %244, <64 x float> %250, <256 x i1> %18)
  %261 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %245, <64 x float> %253, <256 x i1> %18)
  %262 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %246, <64 x float> %256, <256 x i1> %18)
  %263 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %247, <64 x float> %259, <256 x i1> %18)
  %264 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %260, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %265 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %261, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %266 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %262, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %267 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %263, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %268 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %226, <64 x float> %264, <256 x i1> %27)
  %269 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %227, <64 x float> %265, <256 x i1> %27)
  %270 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %228, <64 x float> %266, <256 x i1> %27)
  %271 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %229, <64 x float> %267, <256 x i1> %27)
  %272 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %268, <64 x float> %269, <256 x i1> %27)
  %273 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %272, <64 x float> %270, <256 x i1> %27)
  %274 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %273, <64 x float> %271, <256 x i1> %27)
  %275 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %274, float 0x3EB0C6F7A0000000, <256 x i1> %27)
  %276 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %268, <64 x float> %275, <256 x i1> %27)
  %277 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %269, <64 x float> %275, <256 x i1> %27)
  %278 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %270, <64 x float> %275, <256 x i1> %27)
  %279 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %271, <64 x float> %275, <256 x i1> %27)
  %280 = add i16 %225, 1
  br label %224

281:                                              ; preds = %224
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %226, ptr addrspace(6) %13, <64 x i32> %55, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %227, ptr addrspace(6) %13, <64 x i32> %123, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %228, ptr addrspace(6) %13, <64 x i32> %126, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vscatter.v64f32.v300(<64 x float> %229, ptr addrspace(6) %13, <64 x i32> %129, <256 x i1> %27)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %281
  %282 = add i64 %15, 1
  br label %14, !llvm.loop !1

283:                                              ; preds = %14
  ret void
}

attributes #0 = { nounwind writeonly argmemonly }
attributes #1 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
