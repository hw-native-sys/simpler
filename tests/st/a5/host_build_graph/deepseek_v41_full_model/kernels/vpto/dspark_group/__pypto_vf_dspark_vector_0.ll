; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_dspark_vector_0(ptr addrspace(6) %0) #0 {
  br label %2

2:                                                ; preds = %aivscope.latch, %1
  %3 = phi i64 [ %15, %aivscope.latch ], [ 0, %1 ]
  %4 = icmp slt i64 %3, 1
  br i1 %4, label %5, label %16

5:                                                ; preds = %2
  %6 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %7 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %8 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %9 = extractvalue { <256 x i1>, i32 } %8, 0
  %10 = extractvalue { <256 x i1>, i32 } %8, 1
  %11 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %6, i16 1, <256 x i1> %7)
  %12 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %11, i16 1, <256 x i1> %7)
  %13 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %12, i16 8, <256 x i1> %7)
  %14 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %11, <128 x i16> %13, <256 x i1> %7)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %14, ptr addrspace(6) %0, i32 0, i32 1, i32 0, <256 x i1> %9)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %5
  %15 = add i64 %3, 1
  br label %2, !llvm.loop !1

16:                                               ; preds = %2
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
