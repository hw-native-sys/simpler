; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__preplanned_vector__2_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 21504
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %45, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %46

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = sdiv i64 %1, 512
  %10 = mul i64 %9, 512
  %11 = icmp ne i64 %1, %10
  %12 = icmp slt i64 %1, 0
  %13 = icmp ne i1 %12, false
  %14 = and i1 %11, %13
  %15 = add i64 %9, -1
  %16 = select i1 %14, i64 %15, i64 %9
  %17 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %18 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %8, i32 1)
  br label %19

19:                                               ; preds = %26, %7
  %20 = phi i64 [ %41, %26 ], [ 0, %7 ]
  %21 = phi <128 x i16> [ %37, %26 ], [ %18, %7 ]
  %22 = phi <128 x i16> [ %38, %26 ], [ %18, %7 ]
  %23 = phi <128 x i16> [ %39, %26 ], [ %18, %7 ]
  %24 = phi <128 x i16> [ %40, %26 ], [ %18, %7 ]
  %25 = icmp slt i64 %20, %16
  br i1 %25, label %26, label %42

26:                                               ; preds = %19
  %27 = mul i64 %20, 1024
  %28 = add i64 %27, 512
  %29 = getelementptr i8, ptr addrspace(6) %0, i64 %27
  %30 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6) %29, i32 0, i32 11, i32 0)
  %31 = extractvalue { <256 x i8>, <256 x i8> } %30, 0
  %32 = extractvalue { <256 x i8>, <256 x i8> } %30, 1
  %33 = getelementptr i8, ptr addrspace(6) %0, i64 %28
  %34 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6) %33, i32 0, i32 11, i32 0)
  %35 = extractvalue { <256 x i8>, <256 x i8> } %34, 0
  %36 = extractvalue { <256 x i8>, <256 x i8> } %34, 1
  %37 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %21, <256 x i8> %32, <256 x i1> %17, i32 0)
  %38 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %22, <256 x i8> %32, <256 x i1> %17, i32 1)
  %39 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %23, <256 x i8> %36, <256 x i1> %17, i32 0)
  %40 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %24, <256 x i8> %36, <256 x i1> %17, i32 1)
  %41 = add i64 %20, 1
  br label %19

42:                                               ; preds = %19
  %43 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %21, <128 x i16> %23, <256 x i1> %8)
  %44 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %22, <128 x i16> %24, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %43, ptr addrspace(6) %3, i32 0, i32 1, i32 0, <256 x i1> %8)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %44, ptr addrspace(6) %3, i32 256, i32 1, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %42
  %45 = add i64 %5, 1
  br label %4, !llvm.loop !1

46:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
