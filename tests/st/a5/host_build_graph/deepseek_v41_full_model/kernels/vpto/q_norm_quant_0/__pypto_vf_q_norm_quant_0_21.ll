; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <256 x i8> @llvm.hivm.vdups.z.v256i8(i8, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

define void @__pypto_vf_q_norm_quant_0_21(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  br label %4

4:                                                ; preds = %aivscope.latch, %3
  %5 = phi i64 [ %29, %aivscope.latch ], [ 0, %3 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %30

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %9 = sub i64 %1, %2
  %10 = call <256 x i8> @llvm.hivm.vdups.z.v256i8(i8 0, <256 x i1> %8, i32 1)
  br label %11

11:                                               ; preds = %26, %7
  %12 = phi i64 [ %27, %26 ], [ 0, %7 ]
  %13 = icmp slt i64 %12, %9
  br i1 %13, label %14, label %28

14:                                               ; preds = %11
  %15 = add i64 %2, %12
  %16 = mul i64 %15, 1280
  br label %17

17:                                               ; preds = %20, %14
  %18 = phi i16 [ %25, %20 ], [ 0, %14 ]
  %19 = icmp slt i16 %18, 5
  br i1 %19, label %20, label %26

20:                                               ; preds = %17
  %21 = sext i16 %18 to i64
  %22 = mul i64 %21, 256
  %23 = add i64 %16, %22
  %24 = getelementptr i8, ptr addrspace(6) %0, i64 %23
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %10, ptr addrspace(6) %24, i32 0, i32 0, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vst.vst()
  %25 = add i16 %18, 1
  br label %17

26:                                               ; preds = %17
  call void @llvm.hivm.mem.bar.vst.vst()
  %27 = add i64 %12, 1
  br label %11

28:                                               ; preds = %11
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %28
  %29 = add i64 %5, 1
  br label %4, !llvm.loop !1

30:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
