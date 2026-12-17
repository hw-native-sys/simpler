; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

define void @__pypto_vf__preplanned_vector__2_4(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i16, ptr addrspace(6) %0, i64 256
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 640
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %34, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %35

7:                                                ; preds = %4
  %8 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %2, i32 256, i32 0, i32 0)
  %9 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 0, i32 0, i32 0)
  %10 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 256, i32 0, i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %13 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 128, i32 0)
  %14 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %15 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %9, <128 x i16> %8, <256 x i1> %11)
  %16 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -1, <256 x i1> %11, i32 1)
  %17 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %10, <128 x i16> %8, <256 x i1> %11)
  %18 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %11, i32 1)
  %19 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %14, i16 8, <256 x i1> %11)
  %20 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %12, <128 x i16> %16, <256 x i1> %15)
  %21 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %13, <128 x i16> %16, <256 x i1> %17)
  %22 = call <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16> %20, <128 x i16> %21, <256 x i1> %11)
  %23 = call <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16> %22, <256 x i1> %11)
  %24 = call <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16> %23, <256 x i1> %11, i32 1)
  %25 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16> %12, <128 x i16> %24, <256 x i1> %11)
  %26 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v128i16(<128 x i16> %13, <128 x i16> %24, <256 x i1> %11)
  %27 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %19, <128 x i16> %24, <256 x i1> %11)
  %28 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %9, <128 x i16> %18, <256 x i1> %25)
  %29 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %10, <128 x i16> %18, <256 x i1> %26)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %27, ptr addrspace(6) %0, i32 0, i32 1, i32 0, <256 x i1> %11)
  %30 = call <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16> %28, <128 x i16> %29, <256 x i1> %11)
  %31 = call <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16> %30, <256 x i1> %11)
  %32 = call <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16> %31, <256 x i1> %11, i32 1)
  %33 = call <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16> %32, <128 x i16> %8, <256 x i1> %11)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %33, ptr addrspace(6) %0, i32 256, i32 1, i32 0, <256 x i1> %11)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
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
