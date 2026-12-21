; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__markov_proposal_vector_1(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 6464
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %23, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %24

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -8388608, <256 x i1> %8, i32 1)
  %10 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  %11 = bitcast <64 x i32> %9 to <64 x float>
  br label %12

12:                                               ; preds = %15, %7
  %13 = phi i64 [ %21, %15 ], [ 0, %7 ]
  %14 = icmp slt i64 %13, %1
  br i1 %14, label %15, label %22

15:                                               ; preds = %12
  %16 = mul i64 %13, 64
  %17 = mul i64 %16, 4
  %18 = getelementptr i8, ptr addrspace(6) %0, i64 %17
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %11, ptr addrspace(6) %18, i32 0, i32 2, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vst.vst()
  %19 = mul i64 %16, 4
  %20 = getelementptr i8, ptr addrspace(6) %3, i64 %19
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %10, ptr addrspace(6) %20, i32 0, i32 2, i32 0, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vst.vst()
  %21 = add i64 %13, 1
  br label %12

22:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %22
  %23 = add i64 %5, 1
  br label %4, !llvm.loop !1

24:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
