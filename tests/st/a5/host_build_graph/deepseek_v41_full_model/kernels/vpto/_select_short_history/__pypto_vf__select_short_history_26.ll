; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__select_short_history_26(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 16640
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 24968
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 33160
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %42, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %43

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = getelementptr i16, ptr addrspace(6) %3, i64 0
  %12 = getelementptr i32, ptr addrspace(6) %5, i64 0
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %10, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %10, i32 1)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %10, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  br label %17

17:                                               ; preds = %22, %9
  %18 = phi i16 [ %40, %22 ], [ 0, %9 ]
  %19 = phi ptr addrspace(6) [ %25, %22 ], [ %11, %9 ]
  %20 = phi ptr addrspace(6) [ %39, %22 ], [ %12, %9 ]
  %21 = icmp slt i16 %18, 8
  br i1 %21, label %22, label %41

22:                                               ; preds = %17
  %23 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %19, i32 128, i32 14, i32 1)
  %24 = extractvalue { <128 x i16>, ptr addrspace(6) } %23, 0
  %25 = extractvalue { <128 x i16>, ptr addrspace(6) } %23, 1
  %26 = bitcast <128 x i16> %24 to <64 x i32>
  %27 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %26, <64 x i32> %16, <256 x i1> %10)
  %28 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %26, i16 3, <256 x i1> %10)
  %29 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %26, <64 x i32> %14, <256 x i1> %10)
  %30 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %4, <64 x i32> %28, <256 x i1> %27)
  %31 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %30, i16 3, <256 x i1> %10)
  %32 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %31, <64 x i32> %29, <256 x i1> %10)
  %33 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %32, i16 7, <256 x i1> %10)
  %34 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %32, <64 x i32> %15, <256 x i1> %10)
  %35 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %0, <64 x i32> %33, <256 x i1> %27)
  %36 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %35, i16 7, <256 x i1> %10)
  %37 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %36, <64 x i32> %34, <256 x i1> %10)
  %38 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %37, <64 x i32> %13, <256 x i1> %27)
  %39 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %38, ptr addrspace(6) %20, i32 256, i32 2, i32 1, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %40 = add i16 %18, 1
  br label %17

41:                                               ; preds = %17
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %41
  %42 = add i64 %7, 1
  br label %6, !llvm.loop !1

43:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
