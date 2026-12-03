; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__select_short_history_15(ptr addrspace(6) %0, i16 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 17152
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %20, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %21

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 0, i32 0, i32 0)
  %10 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 256, i32 0, i32 0)
  %11 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %12 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 128, i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 1)
  %14 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 %1, <256 x i1> %8, i32 1)
  %15 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %9, <128 x i16> %14, <256 x i1> %8)
  %16 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %10, <128 x i16> %14, <256 x i1> %8)
  %17 = call <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16> %11, <256 x i1> %15)
  %18 = call <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16> %12, <256 x i1> %16)
  %19 = call <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16> %17, <128 x i16> %18, <256 x i1> %13)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %19, ptr addrspace(6) %0, i32 0, i32 4, i32 0, <256 x i1> undef)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
  %20 = add i64 %5, 1
  br label %4, !llvm.loop !1

21:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
