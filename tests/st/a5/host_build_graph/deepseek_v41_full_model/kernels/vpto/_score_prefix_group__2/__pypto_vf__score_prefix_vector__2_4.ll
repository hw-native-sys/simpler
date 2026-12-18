; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshls.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vadd.s.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_prefix_vector__2_4(ptr addrspace(6) %0) #0 {
  br label %2

2:                                                ; preds = %aivscope.latch, %1
  %3 = phi i64 [ %34, %aivscope.latch ], [ 0, %1 ]
  %4 = icmp slt i64 %3, 1
  br i1 %4, label %5, label %35

5:                                                ; preds = %2
  %6 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %7 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %8 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %9 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 256, i32 0, i32 0)
  %10 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 512, i32 0, i32 0)
  %11 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 768, i32 0, i32 0)
  %12 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 1024, i32 0, i32 0)
  %13 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 1280, i32 0, i32 0)
  %14 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 1536, i32 0, i32 0)
  %15 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %0, i32 1792, i32 0, i32 0)
  %16 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 15, <256 x i1> %6, i32 1)
  %17 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 16, <256 x i1> %6, i32 1)
  %18 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32, <256 x i1> %6, i32 1)
  %19 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %7, <128 x i16> %16, <256 x i1> %6)
  %20 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %7, <128 x i16> %17, <256 x i1> %6)
  %21 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %7, <128 x i16> %18, <256 x i1> %6)
  %22 = call <128 x i16> @llvm.hivm.vshls.s.x.v128i16(<128 x i16> %19, i16 1, <256 x i1> %6)
  %23 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %20, i16 4, <256 x i1> %6)
  %24 = call <128 x i16> @llvm.hivm.vadd.s.x.v128i16(<128 x i16> %22, <128 x i16> %23, <256 x i1> %6)
  %25 = call <128 x i16> @llvm.hivm.vadd.s.x.v128i16(<128 x i16> %24, <128 x i16> %21, <256 x i1> %6)
  %26 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %8, <128 x i16> %25)
  %27 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %9, <128 x i16> %25)
  %28 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %10, <128 x i16> %25)
  %29 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %11, <128 x i16> %25)
  %30 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %12, <128 x i16> %25)
  %31 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %13, <128 x i16> %25)
  %32 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %14, <128 x i16> %25)
  %33 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %15, <128 x i16> %25)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %26, ptr addrspace(6) %0, i32 0, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %27, ptr addrspace(6) %0, i32 256, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %28, ptr addrspace(6) %0, i32 512, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %29, ptr addrspace(6) %0, i32 768, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %30, ptr addrspace(6) %0, i32 1024, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %31, ptr addrspace(6) %0, i32 1280, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %32, ptr addrspace(6) %0, i32 1536, i32 1, i32 0, <256 x i1> %6)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %33, ptr addrspace(6) %0, i32 1792, i32 1, i32 0, <256 x i1> %6)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %5
  %34 = add i64 %3, 1
  br label %2, !llvm.loop !1

35:                                               ; preds = %2
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
