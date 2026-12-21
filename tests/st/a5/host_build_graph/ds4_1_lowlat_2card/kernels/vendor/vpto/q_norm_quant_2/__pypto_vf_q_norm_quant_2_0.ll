; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_2_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 2848
  %3 = getelementptr float, ptr addrspace(6) %0, i64 1104
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 1184
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %47, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %48

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 20)
  %11 = extractvalue { <256 x i1>, i32 } %10, 0
  %12 = extractvalue { <256 x i1>, i32 } %10, 1
  %13 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %14 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %2, i32 0, i32 14, i32 0)
  %15 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %16 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  %17 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %18 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %13, i32 16, <256 x i1> %11)
  %19 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %14, <256 x i1> %15, i32 0)
  %20 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %9, i32 1)
  br label %21

21:                                               ; preds = %26, %8
  %22 = phi i16 [ %45, %26 ], [ 0, %8 ]
  %23 = phi ptr addrspace(6) [ %32, %26 ], [ %16, %8 ]
  %24 = phi ptr addrspace(6) [ %44, %26 ], [ %17, %8 ]
  %25 = icmp slt i16 %22, 6
  br i1 %25, label %26, label %46

26:                                               ; preds = %21
  %27 = sext i16 %22 to i64
  %28 = trunc i64 %27 to i32
  %29 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %18, i32 %28, <256 x i1> %11)
  %30 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %23, i32 128, i32 14, i32 1)
  %31 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %30, 0
  %32 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %30, 1
  %33 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %3, <64 x i32> %29, <256 x i1> %11)
  %34 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %31, <256 x i1> %15, i32 0)
  %35 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %33, <256 x i1> %11)
  %36 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %35, <256 x i1> %9, i32 1)
  %37 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %36, float 0x3F499999A0000000, <256 x i1> %9)
  %38 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %37, float 0x3EB0C6F7A0000000, <256 x i1> %9)
  %39 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %20, <64 x float> %38, <256 x i1> %9)
  %40 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %39, <256 x i1> %9)
  %41 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %34, <64 x float> %40, <256 x i1> %9)
  %42 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %41, <64 x float> %19, <256 x i1> %9)
  %43 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %42, <256 x i1> %9, i32 0, i32 0, i32 0)
  %44 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %43, ptr addrspace(6) %24, i32 128, i32 7, i32 1, <256 x i1> %9)
  %45 = add i16 %22, 1
  br label %21

46:                                               ; preds = %21
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %46
  %47 = add i64 %6, 1
  br label %5, !llvm.loop !1

48:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
