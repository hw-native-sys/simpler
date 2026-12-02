; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__preplanned_vector__2_6(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i16, ptr addrspace(6) %0, i64 16384
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 16896
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %12, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %13

7:                                                ; preds = %4
  %8 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %2, i32 256, i32 0, i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %10 = bitcast <128 x i16> %8 to <64 x i32>
  %11 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %0, <64 x i32> %10, <256 x i1> %9)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %11, ptr addrspace(6) %3, i32 0, i32 1, i32 0, <256 x i1> %9)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
  %12 = add i64 %5, 1
  br label %4, !llvm.loop !1

13:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
