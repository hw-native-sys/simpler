; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__sparse_swa_vector_4(ptr addrspace(6) %0) #0 {
  br label %2

2:                                                ; preds = %aivscope.latch, %1
  %3 = phi i64 [ %27, %aivscope.latch ], [ 0, %1 ]
  %4 = icmp slt i64 %3, 1
  br i1 %4, label %5, label %28

5:                                                ; preds = %2
  %6 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %7 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %6, i32 1)
  br label %8

8:                                                ; preds = %24, %5
  %9 = phi i16 [ %25, %24 ], [ 0, %5 ]
  %10 = icmp slt i16 %9, 32
  br i1 %10, label %11, label %26

11:                                               ; preds = %8
  %12 = sext i16 %9 to i64
  %13 = mul i64 %12, 1024
  br label %14

14:                                               ; preds = %17, %11
  %15 = phi i16 [ %23, %17 ], [ 0, %11 ]
  %16 = icmp slt i16 %15, 8
  br i1 %16, label %17, label %24

17:                                               ; preds = %14
  %18 = sext i16 %15 to i64
  %19 = mul i64 %18, 128
  %20 = add i64 %13, %19
  %21 = mul i64 %20, 2
  %22 = getelementptr i8, ptr addrspace(6) %0, i64 %21
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %7, ptr addrspace(6) %22, i32 0, i32 1, i32 0, <256 x i1> %6)
  %23 = add i16 %15, 1
  br label %14

24:                                               ; preds = %14
  %25 = add i16 %9, 1
  br label %8

26:                                               ; preds = %8
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %26
  %27 = add i64 %3, 1
  br label %2, !llvm.loop !1

28:                                               ; preds = %2
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
