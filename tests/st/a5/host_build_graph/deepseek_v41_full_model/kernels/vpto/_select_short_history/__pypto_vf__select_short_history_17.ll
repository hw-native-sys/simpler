; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i8> @llvm.hivm.vdups.z.v256i8(i8, <256 x i1>, i32)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8>, <256 x i8>, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__select_short_history_17(ptr addrspace(6) %0, i64 %1, i8 %2) #0 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 16384
  br label %5

5:                                                ; preds = %aivscope.latch, %3
  %6 = phi i64 [ %37, %aivscope.latch ], [ 0, %3 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %38

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %11 = sdiv i64 %1, 256
  %12 = mul i64 %11, 256
  %13 = icmp ne i64 %1, %12
  %14 = icmp slt i64 %1, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %9, i32 1)
  %20 = call <256 x i8> @llvm.hivm.vdups.z.v256i8(i8 %2, <256 x i1> %10, i32 1)
  br label %21

21:                                               ; preds = %26, %8
  %22 = phi i64 [ %35, %26 ], [ 0, %8 ]
  %23 = phi <128 x i16> [ %33, %26 ], [ %19, %8 ]
  %24 = phi <128 x i16> [ %34, %26 ], [ %19, %8 ]
  %25 = icmp slt i64 %22, %18
  br i1 %25, label %26, label %36

26:                                               ; preds = %21
  %27 = mul i64 %22, 512
  %28 = getelementptr i8, ptr addrspace(6) %0, i64 %27
  %29 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6) %28, i32 0, i32 11, i32 0)
  %30 = extractvalue { <256 x i8>, <256 x i8> } %29, 0
  %31 = extractvalue { <256 x i8>, <256 x i8> } %29, 1
  %32 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8> %31, <256 x i8> %20, <256 x i1> %10)
  %33 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %23, <256 x i8> %30, <256 x i1> %32, i32 0)
  %34 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %24, <256 x i8> %30, <256 x i1> %32, i32 1)
  %35 = add i64 %22, 1
  br label %21

36:                                               ; preds = %21
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %23, ptr addrspace(6) %4, i32 0, i32 1, i32 0, <256 x i1> %9)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %24, ptr addrspace(6) %4, i32 256, i32 1, i32 0, <256 x i1> %9)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %36
  %37 = add i64 %6, 1
  br label %5, !llvm.loop !1

38:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
