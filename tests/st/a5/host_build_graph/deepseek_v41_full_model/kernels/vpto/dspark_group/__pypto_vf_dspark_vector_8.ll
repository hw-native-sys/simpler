; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_dspark_vector_8(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 8192
  %3 = getelementptr float, ptr addrspace(6) %0, i64 8320
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %37, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %38

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  br label %9

9:                                                ; preds = %34, %7
  %10 = phi i16 [ %35, %34 ], [ 0, %7 ]
  %11 = phi ptr addrspace(6) [ %18, %34 ], [ %2, %7 ]
  %12 = icmp slt i16 %10, 32
  br i1 %12, label %13, label %36

13:                                               ; preds = %9
  %14 = sext i16 %10 to i64
  %15 = mul i64 %14, 512
  %16 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %11, i32 4, i32 3, i32 1)
  %17 = extractvalue { <64 x float>, ptr addrspace(6) } %16, 0
  %18 = extractvalue { <64 x float>, ptr addrspace(6) } %16, 1
  br label %19

19:                                               ; preds = %22, %13
  %20 = phi i16 [ %33, %22 ], [ 0, %13 ]
  %21 = icmp slt i16 %20, 8
  br i1 %21, label %22, label %34

22:                                               ; preds = %19
  %23 = sext i16 %20 to i64
  %24 = mul i64 %23, 64
  %25 = add i64 %15, %24
  %26 = mul i64 %25, 4
  %27 = getelementptr i8, ptr addrspace(6) %3, i64 %26
  %28 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %27, i32 0, i32 0, i32 0)
  %29 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %28, <64 x float> %17, <256 x i1> %8)
  %30 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %29, <256 x i1> %8, i32 0, i32 0, i32 0)
  %31 = mul i64 %25, 2
  %32 = getelementptr i8, ptr addrspace(6) %0, i64 %31
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %30, ptr addrspace(6) %32, i32 0, i32 7, i32 0, <256 x i1> %8)
  %33 = add i16 %20, 1
  br label %19

34:                                               ; preds = %19
  %35 = add i16 %10, 1
  br label %9

36:                                               ; preds = %9
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %36
  %37 = add i64 %5, 1
  br label %4, !llvm.loop !1

38:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
