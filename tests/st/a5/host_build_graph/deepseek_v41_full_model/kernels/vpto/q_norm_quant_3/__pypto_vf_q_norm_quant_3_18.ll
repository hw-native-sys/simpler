; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_3_18(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %3 = getelementptr float, ptr addrspace(6) %0, i64 10304
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 93696
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %51, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %52

8:                                                ; preds = %5
  %9 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %14

14:                                               ; preds = %48, %8
  %15 = phi i16 [ %49, %48 ], [ 0, %8 ]
  %16 = icmp slt i16 %15, 16
  br i1 %16, label %17, label %50

17:                                               ; preds = %14
  %18 = sext i16 %15 to i64
  %19 = trunc i64 %18 to i32
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %19, <256 x i1> %10, i32 1)
  %21 = mul i64 %18, 1280
  %22 = bitcast <64 x float> %11 to <64 x i32>
  %23 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %22, <64 x i32> %20)
  %24 = bitcast <64 x i32> %23 to <64 x float>
  %25 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %24, <256 x i1> %12)
  %26 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %25, <256 x i1> %10, i32 1)
  br label %27

27:                                               ; preds = %31, %17
  %28 = phi i16 [ %47, %31 ], [ 0, %17 ]
  %29 = phi ptr addrspace(6) [ %40, %31 ], [ %9, %17 ]
  %30 = icmp slt i16 %28, 20
  br i1 %30, label %31, label %48

31:                                               ; preds = %27
  %32 = sext i16 %28 to i64
  %33 = mul i64 %32, 64
  %34 = add i64 %21, %33
  %35 = mul i64 %34, 4
  %36 = getelementptr i8, ptr addrspace(6) %3, i64 %35
  %37 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %36, i32 0, i32 0, i32 0)
  %38 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %29, i32 128, i32 14, i32 1)
  %39 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %38, 0
  %40 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %38, 1
  %41 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %39, <256 x i1> %13, i32 0)
  %42 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %37, <64 x float> %26, <256 x i1> %10)
  %43 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %42, <64 x float> %41, <256 x i1> %10)
  %44 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %43, <256 x i1> %10, i32 0, i32 0, i32 0)
  %45 = mul i64 %34, 2
  %46 = getelementptr i8, ptr addrspace(6) %0, i64 %45
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %44, ptr addrspace(6) %46, i32 0, i32 7, i32 0, <256 x i1> %10)
  %47 = add i16 %28, 1
  br label %27

48:                                               ; preds = %27
  %49 = add i16 %15, 1
  br label %14

50:                                               ; preds = %14
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %50
  %51 = add i64 %6, 1
  br label %5, !llvm.loop !1

52:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
