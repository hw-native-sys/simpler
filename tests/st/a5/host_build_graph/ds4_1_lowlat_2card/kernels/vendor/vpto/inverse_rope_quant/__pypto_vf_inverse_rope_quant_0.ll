; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_inverse_rope_quant_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 6144
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 4096
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %48, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %49

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = getelementptr bfloat, ptr addrspace(6) %3, i64 448
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %9, i16 1, <256 x i1> %8)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %8, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %12, i16 1, <256 x i1> %8)
  %15 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %9, <64 x i32> %13, <256 x i1> %8)
  %16 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %9, <64 x i32> %14, <256 x i1> %8)
  %17 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %16, i16 1, <256 x i1> %8)
  %18 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %15, <64 x i32> %17, <256 x i1> %8)
  %19 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32> %18, <64 x i32> %9, <256 x i1> %8)
  br label %20

20:                                               ; preds = %24, %7
  %21 = phi i16 [ %46, %24 ], [ 0, %7 ]
  %22 = phi ptr addrspace(6) [ %45, %24 ], [ %10, %7 ]
  %23 = icmp slt i16 %21, 6
  br i1 %23, label %24, label %47

24:                                               ; preds = %20
  %25 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %22, i32 1024, i32 14, i32 1)
  %26 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %25, 0
  %27 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %25, 1
  %28 = sext i16 %21 to i64
  %29 = mul i64 %28, 32
  %30 = getelementptr float, ptr addrspace(6) %2, i64 %29
  %31 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %30, <64 x i32> %12, <256 x i1> %8)
  %32 = getelementptr float, ptr addrspace(6) %0, i64 %29
  %33 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %32, <64 x i32> %12, <256 x i1> %8)
  %34 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %26, <256 x i1> %11, i32 0)
  %35 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %31, float -1.000000e+00, <256 x i1> %8)
  %36 = bitcast <64 x float> %34 to <64 x i32>
  %37 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %36, <64 x i32> %18)
  %38 = bitcast <64 x i32> %37 to <64 x float>
  %39 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %34, <64 x float> %33, <256 x i1> %8)
  %40 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %38, <64 x float> %35, <256 x i1> %8)
  %41 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %39, <64 x float> %40, <256 x i1> %8)
  %42 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %40, <64 x float> %39, <256 x i1> %8)
  %43 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %41, <64 x float> %42, <256 x i1> %19)
  %44 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %43, <256 x i1> %8, i32 0, i32 0, i32 0)
  %45 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %44, ptr addrspace(6) %22, i32 1024, i32 7, i32 1, <256 x i1> %8)
  %46 = add i16 %21, 1
  br label %20

47:                                               ; preds = %20
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %47
  %48 = add i64 %5, 1
  br label %4, !llvm.loop !1

49:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
