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

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_q_norm_quant_5_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 2848
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1104
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 1184
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %45, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %46

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 20)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  %14 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %15 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %3, i32 0, i32 14, i32 0)
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %17 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %14, i32 16, <256 x i1> %12)
  %18 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %15, <256 x i1> %16, i32 0)
  %19 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %10, i32 1)
  br label %20

20:                                               ; preds = %23, %9
  %21 = phi i64 [ %43, %23 ], [ 0, %9 ]
  %22 = icmp slt i64 %21, %1
  br i1 %22, label %23, label %44

23:                                               ; preds = %20
  %24 = trunc i64 %21 to i32
  %25 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %17, i32 %24, <256 x i1> %12)
  %26 = mul i64 %21, 64
  %27 = mul i64 %26, 2
  %28 = getelementptr i8, ptr addrspace(6) %5, i64 %27
  %29 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %28, i32 0, i32 14, i32 0)
  %30 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %4, <64 x i32> %25, <256 x i1> %12)
  %31 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %29, <256 x i1> %16, i32 0)
  %32 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %30, <256 x i1> %12)
  %33 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %32, <256 x i1> %10, i32 1)
  %34 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %33, float 0x3F499999A0000000, <256 x i1> %10)
  %35 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %34, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %36 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %19, <64 x float> %35, <256 x i1> %10)
  %37 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %36, <256 x i1> %10)
  %38 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %31, <64 x float> %37, <256 x i1> %10)
  %39 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %38, <64 x float> %18, <256 x i1> %10)
  %40 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %39, <256 x i1> %10, i32 0, i32 0, i32 0)
  %41 = mul i64 %26, 2
  %42 = getelementptr i8, ptr addrspace(6) %0, i64 %41
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %40, ptr addrspace(6) %42, i32 0, i32 7, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %43 = add i64 %21, 1
  br label %20

44:                                               ; preds = %20
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %44
  %45 = add i64 %7, 1
  br label %6, !llvm.loop !1

46:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
