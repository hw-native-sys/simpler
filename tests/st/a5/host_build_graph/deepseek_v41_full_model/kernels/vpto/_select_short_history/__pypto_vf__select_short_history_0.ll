; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__select_short_history_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %34, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %35

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %10 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %8, i32 1)
  br label %11

11:                                               ; preds = %16, %7
  %12 = phi i64 [ %32, %16 ], [ 0, %7 ]
  %13 = phi <128 x i16> [ %30, %16 ], [ %10, %7 ]
  %14 = phi <128 x i16> [ %31, %16 ], [ %10, %7 ]
  %15 = icmp slt i64 %12, %1
  br i1 %15, label %16, label %33

16:                                               ; preds = %11
  %17 = mul i64 %12, 256
  %18 = add i64 %17, 128
  %19 = mul i64 %17, 2
  %20 = getelementptr i8, ptr addrspace(6) %0, i64 %19
  %21 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %20, i32 0, i32 0, i32 0)
  %22 = mul i64 %18, 2
  %23 = getelementptr i8, ptr addrspace(6) %0, i64 %22
  %24 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %23, i32 0, i32 0, i32 0)
  %25 = bitcast <128 x i16> %21 to <256 x i8>
  %26 = bitcast <128 x i16> %24 to <256 x i8>
  %27 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %25, <256 x i8> %26)
  %28 = extractvalue { <256 x i8>, <256 x i8> } %27, 0
  %29 = extractvalue { <256 x i8>, <256 x i8> } %27, 1
  %30 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %13, <256 x i8> %29, <256 x i1> %9, i32 0)
  %31 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %14, <256 x i8> %29, <256 x i1> %9, i32 1)
  %32 = add i64 %12, 1
  br label %11

33:                                               ; preds = %11
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %13, ptr addrspace(6) %3, i32 0, i32 1, i32 0, <256 x i1> %8)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %14, ptr addrspace(6) %3, i32 256, i32 1, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %33
  %34 = add i64 %5, 1
  br label %4, !llvm.loop !1

35:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
