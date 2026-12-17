; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__select_compact_prefix_2(ptr addrspace(6) %0, i64 %1, i16 %2) #0 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 16928
  br label %5

5:                                                ; preds = %aivscope.latch, %3
  %6 = phi i64 [ %27, %aivscope.latch ], [ 0, %3 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %28

8:                                                ; preds = %5
  %9 = getelementptr i16, ptr addrspace(6) %0, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %10 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %12

12:                                               ; preds = %16, %8
  %13 = phi i64 [ %25, %16 ], [ 0, %8 ]
  %14 = phi <32 x i8> [ %24, %16 ], [ %10, %8 ]
  %15 = icmp slt i64 %13, %1
  br i1 %15, label %16, label %26

16:                                               ; preds = %12
  %17 = mul i64 %13, 128
  %18 = getelementptr i16, ptr addrspace(6) %4, i64 %17
  %19 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %18, i32 0, i32 0, i32 0)
  %20 = trunc i64 %17 to i16
  %21 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %20, i32 0)
  %22 = call <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16> %19, i16 %2, <256 x i1> %11)
  %23 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %21, <256 x i1> %22, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %24 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %23, ptr addrspace(6) %9, <32 x i8> %14, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %25 = add i64 %13, 1
  br label %12

26:                                               ; preds = %12
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %14, ptr addrspace(6) %9, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %26
  %27 = add i64 %6, 1
  br label %5, !llvm.loop !1

28:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
