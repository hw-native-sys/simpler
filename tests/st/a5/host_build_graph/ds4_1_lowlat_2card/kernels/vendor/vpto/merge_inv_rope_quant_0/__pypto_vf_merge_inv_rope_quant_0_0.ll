; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_merge_inv_rope_quant_0_0(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr float, ptr addrspace(6) %0, i64 320
  %5 = getelementptr float, ptr addrspace(6) %0, i64 832
  %6 = getelementptr float, ptr addrspace(6) %0, i64 1984
  %7 = getelementptr bfloat, ptr addrspace(6) %0, i64 2944
  br label %8

8:                                                ; preds = %aivscope.latch, %3
  %9 = phi i64 [ %80, %aivscope.latch ], [ 0, %3 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %81

11:                                               ; preds = %8
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %13 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %14 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 5)
  %15 = extractvalue { <256 x i1>, i32 } %14, 0
  %16 = extractvalue { <256 x i1>, i32 } %14, 1
  %17 = getelementptr float, ptr addrspace(6) %5, i64 %1
  %18 = getelementptr float, ptr addrspace(6) %4, i64 %1
  %19 = getelementptr float, ptr addrspace(6) %6, i64 %1
  %20 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %21 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 256, i32 0, i32 0)
  %22 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 512, i32 0, i32 0)
  %23 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 768, i32 0, i32 0)
  %24 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 1024, i32 0, i32 0)
  %25 = mul i64 %2, 64
  %26 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %13, i16 6, <256 x i1> %12)
  %27 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %12, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %12, i32 1)
  %29 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %12, i32 1)
  %30 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %12, i32 1)
  %31 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %12, i32 1)
  %32 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %12, i32 1)
  %33 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %17, <64 x i32> %26, <256 x i1> %15)
  %34 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %18, <64 x i32> %26, <256 x i1> %15)
  %35 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %19, <64 x i32> %28, <256 x i1> %12)
  %36 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %33, <64 x float> %27, <256 x i1> %12)
  %37 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %36, <256 x i1> %15, <256 x i1> %12)
  %38 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %34, <64 x float> %35, <256 x i1> %37)
  %39 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %38, <256 x i1> %15)
  %40 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %39, <256 x i1> %12, i32 1)
  %41 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %40, <64 x float> %35, <256 x i1> %12)
  %42 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %38, <64 x float> %41, <256 x i1> %15)
  %43 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %35, <64 x float> %41, <256 x i1> %12)
  %44 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %42, <256 x i1> %15)
  %45 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %43, <256 x i1> %12)
  %46 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %44, <64 x float> %27, <256 x i1> %37)
  %47 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %33, <64 x float> %46, <256 x i1> %15)
  %48 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %47, <256 x i1> %15)
  %49 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %48, <256 x i1> %12, i32 1)
  %50 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %49, <64 x float> %45, <256 x i1> %12)
  %51 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %46, <64 x float> %50, <256 x i1> %15)
  %52 = bitcast <64 x float> %51 to <64 x i32>
  %53 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %52, <64 x i32> %28)
  %54 = bitcast <64 x i32> %53 to <64 x float>
  %55 = bitcast <64 x float> %51 to <64 x i32>
  %56 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %55, <64 x i32> %29)
  %57 = bitcast <64 x i32> %56 to <64 x float>
  %58 = bitcast <64 x float> %51 to <64 x i32>
  %59 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %58, <64 x i32> %30)
  %60 = bitcast <64 x i32> %59 to <64 x float>
  %61 = bitcast <64 x float> %51 to <64 x i32>
  %62 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %61, <64 x i32> %31)
  %63 = bitcast <64 x i32> %62 to <64 x float>
  %64 = bitcast <64 x float> %51 to <64 x i32>
  %65 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %64, <64 x i32> %32)
  %66 = bitcast <64 x i32> %65 to <64 x float>
  %67 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %54, <256 x i1> %12)
  %68 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %21, <64 x float> %57, <256 x i1> %12)
  %69 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %22, <64 x float> %60, <256 x i1> %12)
  %70 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %23, <64 x float> %63, <256 x i1> %12)
  %71 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %24, <64 x float> %66, <256 x i1> %12)
  %72 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %27, <64 x float> %67, <256 x i1> %12)
  %73 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %72, <64 x float> %68, <256 x i1> %12)
  %74 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %73, <64 x float> %69, <256 x i1> %12)
  %75 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %74, <64 x float> %70, <256 x i1> %12)
  %76 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %75, <64 x float> %71, <256 x i1> %12)
  %77 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %76, <256 x i1> %12, i32 0, i32 0, i32 0)
  %78 = mul i64 %25, 2
  %79 = getelementptr i8, ptr addrspace(6) %7, i64 %78
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %77, ptr addrspace(6) %79, i32 0, i32 7, i32 0, <256 x i1> %12)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %11
  %80 = add i64 %9, 1
  br label %8, !llvm.loop !1

81:                                               ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
